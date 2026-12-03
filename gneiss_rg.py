"""Standalone GNEISS red/green inversion from gneiss_rg.ipynb.

Uses config.toml beside this file or ASISPECTRAL_CONFIG. Writes only the RG
inversion HDF5 (plus the shared TIFF index cache); skips notebook plots/scans.
Existing compatible output is resumed. Stale outputs are rejected, not replaced.
Submit with: sbatch run_rg_inversion.sh
"""

if __name__ == "__main__":
    import datetime as dt
    import functools
    import glob
    import json
    import os
    import re
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    import h5py
    import numpy as np
    import pymap3d as pm
    import tifffile
    from astropy.io import fits
    from apexpy import Apex
    from scipy.io import readsav
    from scipy.interpolate import griddata
    from scipy.ndimage import distance_transform_edt, label as connected_component_labels
    from scipy.spatial import Delaunay
    from skimage.restoration import cycle_spin, denoise_wavelet

    project_root = Path(__file__).resolve().parent
    local_src = str(project_root / 'src')
    for import_path in (local_src,):
        if import_path not in sys.path:
            sys.path.insert(0, import_path)

    from asispectralinversion.inversion import (
        calculate_E0_Q_v2_RGonly,
        calculate_Sig,
        load_lookup_tables,
        load_lookup_tables_directory,
    )
    from asispectralinversion.config import load_config
    from asispectralinversion.ownership import (
        OWNERSHIP_METHOD,
        fixed_camera_ownership,
        combine_owned_products,
    )
    from asi_shared.calibration import (
        EXPOSURE_TIME_S_BY_COLOR,
        GREEN_RAYLEIGH_SECONDS_PER_COUNT,
        RED_RAYLEIGH_SECONDS_PER_COUNT,
    )
    from asi_shared.background import BACKGROUND_EDGE_BUFFER_PX, estimate_scalar_background, physical_offsky_mask
    from asi_shared.starmaps import azel2geo
    from contextlib import closing
    from asispectralinversion.rg_series import snapshot_rg_worker, iter_rg_series


    run_config = load_config(project_root=project_root)
    date = run_config.date
    start = run_config.start
    end = run_config.end
    step_seconds = run_config.step_seconds
    apex_reference_time = run_config.apex_reference_time

    station = 'VEE'
    sites = ('ARV', 'VEE', 'BVR')
    site_coordinates = {
        'ARV': {'latitude': 68.127, 'longitude': -145.533},
        'VEE': {'latitude': 67.013, 'longitude': -146.407},
        'BVR': {'latitude': 66.360, 'longitude': -147.400},
    }
    site_config = {
        site: {
            **site_coordinates[site],
            'calibration_r_s_per_count': {
                'red': RED_RAYLEIGH_SECONDS_PER_COUNT[site],
                'green': GREEN_RAYLEIGH_SECONDS_PER_COUNT[site],
            },
            'exposure_seconds': dict(EXPOSURE_TIME_S_BY_COLOR),
        }
        for site in sites
    }
    frames_to_coadd = {'red': 1, 'green': 3}
    common_mapping_altitude_km = 110.0
    target_grid_spacing_km = run_config.target_grid_spacing_km
    decimation = run_config.decimation
    diagnostic_time = run_config.diagnostic_time

    enable_wavelet_denoising = True
    wavelet_max_shifts = {'red': 3, 'green': 3, 'blue': 4, '8446': 3}
    background_edge_buffer_px = BACKGROUND_EDGE_BUFFER_PX

    # Performance switches; these do not change wavelet_max_shifts.
    use_precomputed_regridding = True
    cache_tiff_frames = True
    parallel_sites = False
    timestamp_workers = run_config.timestamp_workers
    tiff_frame_cache_size = 128

    # Optional channels are retained for future diagnostics but do not affect the RG inversion.
    save_blue_diagnostics = False
    include_8446_diagnostics = False       # 844.6 nm: starmap and calibration do not yet exist

    calculate_conductances = True
    save_results = True
    overwrite_output = False  # Resume the strict-ownership file; set True to recompute it.
    output_file = run_config.paths.output_root / f'gneiss_rg_{start.replace(":", "")}_{end.replace(":", "")}_step{step_seconds:g}s_fixed_ownership.h5'

    image_root = run_config.paths.image_root
    starmap_root = run_config.paths.starmap_root
    glow_root = run_config.paths.glow_root

    def parse_utc(value):
        return dt.datetime.strptime(f'{date} {value}', '%Y%m%d %H:%M:%S.%f' if '.' in value else '%Y%m%d %H:%M:%S')

    start_datetime = parse_utc(start)
    end_datetime = parse_utc(end)
    if end_datetime < start_datetime:
        raise ValueError('end must not be earlier than start')
    if step_seconds <= 0:
        raise ValueError('step_seconds must be positive')

    target_times = []
    current = start_datetime
    while current <= end_datetime:
        target_times.append(current)
        current += dt.timedelta(seconds=step_seconds)

    print(f'{len(target_times)} inversions from {target_times[0]} through {target_times[-1]} UTC')
    print(f'Target global-grid spacing: {target_grid_spacing_km:g} km; decimation={decimation}')

    def one_match(pattern):
        matches = sorted(glob.glob(str(pattern)))
        if len(matches) != 1:
            raise FileNotFoundError(f'Expected one match for {pattern}, found {len(matches)}')
        return matches[0]

    def load_site_lookup(site):
        site_dir = glow_root / site
        def main_file(stem):
            normal = sorted(site_dir.glob(f'{stem}*.bin'))
            if normal:
                return str(normal[0])
            # Some existing GLOW runs concatenated the site directory name to
            # the filename instead of writing inside it.
            return one_match(glow_root / f'{site}{stem}*.bin')
        airglow_dir = site_dir / 'airglow'
        lookup = load_lookup_tables(
            main_file('I6300'), main_file('I5577'), main_file('I4278'),
            main_file('ped3d'), main_file('hall3d'), main_file('edens3d'),
            plot=False,
        )
        airglow = load_lookup_tables(
            one_match(airglow_dir / 'I6300*.bin'),
            one_match(airglow_dir / 'I5577*.bin'),
            one_match(airglow_dir / 'I4278*.bin'),
            one_match(airglow_dir / 'ped3d*.bin'),
            one_match(airglow_dir / 'hall3d*.bin'),
            one_match(airglow_dir / 'edens3d*.bin'),
            plot=False,
        )
        lookup['redbright_airglow'] = airglow['redmat']
        lookup['greenbright_airglow'] = airglow['greenmat']
        lookup['bluebright_airglow'] = airglow['bluemat']
        lookup['sigP_bg'] = airglow['sigPmat']
        lookup['sigH_bg'] = airglow['sigHmat']
        lookup['SigP_bg'] = airglow['SigPmat']
        lookup['SigH_bg'] = airglow['SigHmat']
        return lookup

    lookup_by_site = {site: load_site_lookup(site) for site in sites}
    for site, lookup in lookup_by_site.items():
        print(site, 'GLOW params:', lookup['Params'][:8])

    vee_site_lat = 67.013
    vee_site_lon = -146.407
    emission_altitude_km = {630.0: 180.0, 844.6: 180.0, 557.7: 110.0, 427.8: 107.0}
    starmap_files = {
        630.0: (
            starmap_root / 'red/6300/VEE/VEE_6300_20260210_050100_az.sav',
            starmap_root / 'red/6300/VEE/VEE_6300_20260210_050100_el.sav',
        ),
        557.7: (
            starmap_root / 'green/VEE/GNEISS/VEE_5577_20260210_050145_az.sav',
            starmap_root / 'green/VEE/GNEISS/VEE_5577_20260210_050145_el.sav',
        ),
        427.8: (
            starmap_root / 'blue/VEE/VEE_4278_20260210_050100_az.sav',
            starmap_root / 'blue/VEE/VEE_4278_20260210_050100_el.sav',
        ),
        844.6: None,  # Add the 844.6 nm az/el paths here when they become available.
    }

    def read_idl_starmap(wavelength_nm, minimum_elevation_deg=15.0):
        paths = starmap_files[wavelength_nm]
        if paths is None:
            raise FileNotFoundError(f'No {wavelength_nm} nm az/el starmaps are configured')
        az_path, el_path = paths
        az_data = readsav(az_path, python_dict=True)
        el_data = readsav(el_path, python_dict=True)
        az = np.asarray(az_data[next(iter(az_data))], dtype=float)
        el = np.asarray(el_data[next(iter(el_data))], dtype=float)
        if az.shape != el.shape:
            raise ValueError(f'Az/el shape mismatch for {wavelength_nm} nm')
        invalid = ~np.isfinite(az) | ~np.isfinite(el) | (el < minimum_elevation_deg)
        az[invalid] = np.nan
        el[invalid] = np.nan
        return az, el

    def azel_to_geographic(az, el, altitude_km):
        site_x, site_y, site_z = pm.geodetic2ecef(vee_site_lat, vee_site_lon, 0.0)
        east, north, up = pm.aer2enu(az, el, 1.0)
        vx, vy, vz = pm.enu2uvw(east, north, up, vee_site_lat, vee_site_lon)
        earth = pm.Ellipsoid.from_name('wgs84')
        a2 = (earth.semimajor_axis + altitude_km * 1000.0) ** 2
        c2 = (earth.semiminor_axis + altitude_km * 1000.0) ** 2
        qa = vx**2 / a2 + vy**2 / a2 + vz**2 / c2
        qb = site_x * vx / a2 + site_y * vy / a2 + site_z * vz / c2
        qc = site_x**2 / a2 + site_y**2 / a2 + site_z**2 / c2 - 1.0
        discriminant = qb**2 - qa * qc
        distance = np.where(discriminant >= 0, (np.sqrt(discriminant) - qb) / qa, np.nan)
        lat, lon, _ = pm.ecef2geodetic(site_x + distance * vx, site_y + distance * vy, site_z + distance * vz)
        invalid = ~np.isfinite(az) | ~np.isfinite(el)
        lat[invalid] = np.nan
        lon[invalid] = np.nan
        return lat, lon

    apex = Apex(date=parse_utc(apex_reference_time))

    def mapped_starmap(wavelength_nm):
        az, el = read_idl_starmap(wavelength_nm)
        source_altitude = emission_altitude_km[wavelength_nm]
        lat, lon = azel_to_geographic(az, el, source_altitude)
        valid = np.isfinite(lat) & np.isfinite(lon)
        mapped_lat = np.full(lat.shape, np.nan)
        mapped_lon = np.full(lon.shape, np.nan)
        mapped_lat[valid], mapped_lon[valid], _ = apex.map_to_height(
            lat[valid], lon[valid], source_altitude, common_mapping_altitude_km
        )
        return mapped_lat, mapped_lon

    red_lat, red_lon = mapped_starmap(630.0)
    green_lat, green_lon = mapped_starmap(557.7)
    blue_lat, blue_lon = mapped_starmap(427.8) if save_blue_diagnostics else (None, None)
    print('Red starmap:', red_lat.shape, 'Green starmap:', green_lat.shape, 'Blue diagnostics:', save_blue_diagnostics)

    # Load the ARV/VEE/BVR red and green camera geometry.
    # Paths are explicit because the legacy asi_mapping loader does not include
    # the red/6300 directory component for ARV and BVR.
    site_starmap_files = {
        'ARV': {
            'red': (
                starmap_root / 'red/6300/ARV/ARV_GASI_630_20260209_Az.FIT',
                starmap_root / 'red/6300/ARV/ARV_GASI_630_20260209_El.FIT',
            ),
            'green': (
                starmap_root / 'green/ARV/ARV_GASI_20260209_063700_rot5_full_Az.sav',
                starmap_root / 'green/ARV/ARV_GASI_20260209_063700_rot5_full_El.sav',
            ),
        },
        'VEE': {
            'red': starmap_files[630.0],
            'green': starmap_files[557.7],
        },
        'BVR': {
            'red': (
                starmap_root / 'red/6300/BVR/BVR_GASI_630_20260210_051800_asistarcalibration_full_Az.sav',
                starmap_root / 'red/6300/BVR/BVR_GASI_630_20260210_051800_asistarcalibration_full_El.sav',
            ),
            'green': (
                starmap_root / 'green/BVR/BVR_20260210_090000_750_rot5_Az.sav',
                starmap_root / 'green/BVR/BVR_20260210_090000_750_rot5_El.sav',
            ),
        },
    }

    def read_starmap_array(path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix.lower() in ('.fit', '.fits'):
            return np.asarray(fits.getdata(path), dtype=float)
        data = readsav(path, python_dict=True)
        return np.asarray(data[next(iter(data))], dtype=float)

    def load_site_skymap(site, channel):
        az_path, el_path = site_starmap_files[site][channel]
        az = read_starmap_array(az_path)
        el = read_starmap_array(el_path)
        if az.shape != el.shape:
            raise ValueError(f'{site} {channel} az/el shape mismatch: {az.shape} vs {el.shape}')
        minimum_elevation_deg = 22.0 #if site == 'ARV' else 15.0
        mask = ~np.isfinite(az) | ~np.isfinite(el) | (el < minimum_elevation_deg)
        source_altitude = emission_altitude_km[630.0 if channel == 'red' else 557.7]
        latitude = site_config[site]['latitude']
        longitude = site_config[site]['longitude']
        mapped_lat, mapped_lon = azel2geo(latitude, longitude, az, el, alt=source_altitude)
        return {
            'site_lat': latitude, 'site_lon': longitude,
            'azmt': az, 'elev': el, 'mask': mask,
            'lat': mapped_lat, 'lon': mapped_lon,
            'map_alt_km': source_altitude,
        }

    red_skymaps_by_site = {site: load_site_skymap(site, 'red') for site in sites}
    green_skymaps_by_site = {site: load_site_skymap(site, 'green') for site in sites}

    def map_site_coordinates_to_common(skymap, source_altitude_km):
        source_lat = np.asarray(skymap['lat'], dtype=float)
        source_lon = np.asarray(skymap['lon'], dtype=float)
        base_mask = np.asarray(skymap['mask'], dtype=bool)
        valid = np.isfinite(source_lat) & np.isfinite(source_lon) & ~base_mask
        mapped_lat = np.full(source_lat.shape, np.nan)
        mapped_lon = np.full(source_lon.shape, np.nan)
        mapped_lat[valid], mapped_lon[valid], _ = apex.map_to_height(
            source_lat[valid], source_lon[valid],
            source_altitude_km, common_mapping_altitude_km,
        )
        return mapped_lat, mapped_lon

    mapped_coordinates_by_site = {}
    native_masks_by_site = {}
    for site in sites:
        mapped_coordinates_by_site[site] = {
            'red': map_site_coordinates_to_common(
                red_skymaps_by_site[site], emission_altitude_km[630.0]
            ),
            'green': map_site_coordinates_to_common(
                green_skymaps_by_site[site], emission_altitude_km[557.7]
            ),
        }
        native_masks_by_site[site] = {}
        for channel, skymaps in (
            ('red', red_skymaps_by_site), ('green', green_skymaps_by_site)
        ):
            base_mask = np.asarray(skymaps[site]['mask'], dtype=bool)
            native_masks_by_site[site][channel] = {
                'base': base_mask,
            }

    for site in sites:
        print(
            site,
            'red/green shapes:',
            mapped_coordinates_by_site[site]['red'][0].shape,
            mapped_coordinates_by_site[site]['green'][0].shape,
            'valid native FOV pixels:',
            f"red={np.count_nonzero(~native_masks_by_site[site]['red']['base']):,}",
            f"green={np.count_nonzero(~native_masks_by_site[site]['green']['base']):,}",
        )

    def coordinate_bounds(lat, lon):
        valid = np.isfinite(lat) & np.isfinite(lon)
        return np.nanmin(lat[valid]), np.nanmax(lat[valid]), np.nanmin(lon[valid]), np.nanmax(lon[valid])

    # Union of every site's geometric red and green field of view. Fixed camera
    # ownership is computed on this grid before processing any timestep.
    retained_latitudes = []
    retained_longitudes = []
    for site in sites:
        for channel in ('red', 'green'):
            channel_lat, channel_lon = mapped_coordinates_by_site[site][channel]
            retained = (
                np.isfinite(channel_lat) & np.isfinite(channel_lon)
                & ~native_masks_by_site[site][channel]['base']
            )
            retained_latitudes.append(channel_lat[retained])
            retained_longitudes.append(channel_lon[retained])
    all_latitudes = np.concatenate(retained_latitudes)
    all_longitudes = np.concatenate(retained_longitudes)
    lat_min, lat_max = np.min(all_latitudes), np.max(all_latitudes)
    lon_min, lon_max = np.min(all_longitudes), np.max(all_longitudes)
    mean_latitude = 0.5 * (lat_min + lat_max)
    latitude_step = target_grid_spacing_km / 111.0
    longitude_step = target_grid_spacing_km / (111.0 * np.cos(np.deg2rad(mean_latitude)))
    grid_lat_axis = np.arange(lat_min, lat_max + 0.5 * latitude_step, latitude_step)
    grid_lon_axis = np.arange(lon_min, lon_max + 0.5 * longitude_step, longitude_step)
    gridlon, gridlat = np.meshgrid(grid_lon_axis, grid_lat_axis, indexing='xy')
    decgridlat = gridlat[::decimation, ::decimation]
    decgridlon = gridlon[::decimation, ::decimation]

    def interpolation_geometry(lat, lon):
        valid = np.isfinite(lat) & np.isfinite(lon)
        points = np.column_stack((lon[valid], lat[valid]))
        targets = np.column_stack((gridlon.ravel(), gridlat.ravel()))
        return valid, points, targets

    red_coord_valid, red_points, grid_targets = interpolation_geometry(red_lat, red_lon)
    green_coord_valid, green_points, _ = interpolation_geometry(green_lat, green_lon)
    if save_blue_diagnostics:
        blue_coord_valid, blue_points, _ = interpolation_geometry(blue_lat, blue_lon)
    channel_starmaps_by_site = {}
    for site in sites:
        channel_starmaps_by_site[site] = {}
        for channel in ('red', 'green'):
            channel_lat, channel_lon = mapped_coordinates_by_site[site][channel]
            coordinate_valid, points, _ = interpolation_geometry(channel_lat, channel_lon)
            channel_starmaps_by_site[site][channel] = (
                channel_lat, channel_lon, coordinate_valid, points
            )

    def build_linear_regridder(points, targets):
        triangulation = Delaunay(points)
        simplex = triangulation.find_simplex(targets)
        inside = simplex >= 0
        vertices = np.zeros((targets.shape[0], 3), dtype=np.int32)
        weights = np.zeros((targets.shape[0], 3), dtype=np.float64)
        inside_simplex = simplex[inside]
        vertices[inside] = triangulation.simplices[inside_simplex]
        transform = triangulation.transform[inside_simplex]
        barycentric = np.einsum(
            'nij,nj->ni', transform[:, :2, :], targets[inside] - transform[:, 2, :]
        )
        weights[inside, :2] = barycentric
        weights[inside, 2] = 1.0 - barycentric.sum(axis=1)
        return {'inside': inside, 'vertices': vertices, 'weights': weights}

    precomputed_regridders = {
        site: {
            channel: build_linear_regridder(
                channel_starmaps_by_site[site][channel][3], grid_targets
            )
            for channel in ('red', 'green')
        }
        for site in sites
    }
    print('Global union grid:', gridlat.shape, 'Inversion grid:', decgridlat.shape)
    print(f'Grid spacing ≈ {target_grid_spacing_km:g} km')
    print('Fixed Apex reference time:', parse_utc(apex_reference_time), 'UTC')

    from asi_shared.detector import correct_detector_frame
    def discover_site_tiffs(site, channel):
        if channel == 'red':
            directories = [image_root / 'red' / '6300' / site]
            if site == 'VEE':
                directories.insert(0, image_root / 'red' / '6300' / 'VEE' / 'GNEISS')
        elif channel == 'green':
            directories = [image_root / 'green' / site]
            if site == 'VEE':
                directories.insert(0, image_root / 'green' / 'VEE' / 'GNEISS')
        else:
            raise ValueError(f'Unsupported channel: {channel}')
        paths = {
            str(path)
            for directory in directories
            for pattern in ('*.tif', '*.tiff')
            for path in directory.glob(pattern)
            if date in path.name
        }
        return sorted(paths)

    channel_files = {
        site: {
            channel: discover_site_tiffs(site, channel)
            for channel in ('red', 'green')
        }
        for site in sites
    }
    channel_cadence_seconds = {'red': 0.9, 'green': 0.3}
    for site in sites:
        for channel in ('red', 'green'):
            if not channel_files[site][channel]:
                raise FileNotFoundError(f'No {site} {channel} TIFF stacks found for {date}')
            print(f'{site} {channel}: {len(channel_files[site][channel])} TIFF stacks')

    def timestamp_from_filename(path):
        match = re.search(r'_(\d{8})_(\d{6})\.tiff?$', Path(path).name, re.IGNORECASE)
        if not match:
            raise ValueError(f'Cannot parse TIFF timestamp from {path}')
        return dt.datetime.strptime(''.join(match.groups()), '%Y%m%d%H%M%S')

    from asispectralinversion.tiff_catalog import TiffPageCountCache

    tiff_catalog_cache = TiffPageCountCache(project_root / '.cache' / 'tiff_page_counts.json')

    def stack_info(path, cadence_seconds):
        start_time = timestamp_from_filename(path)
        page_count = tiff_catalog_cache.page_count(path)
        end_time = start_time + dt.timedelta(seconds=(page_count - 1) * cadence_seconds)
        return start_time, end_time, page_count

    stack_catalog = {
        site: {
            channel: [
                (path, *stack_info(path, channel_cadence_seconds[channel]))
                for path in channel_files[site][channel]
            ]
            for channel in ('red', 'green')
        }
        for site in sites
    }

    @functools.lru_cache(maxsize=None)
    def open_tiff_stack(path):
        return tifffile.TiffFile(path)

    @functools.lru_cache(maxsize=tiff_frame_cache_size)
    def read_tiff_frame_cached(path, index):
        return correct_detector_frame(open_tiff_stack(path).pages[index].asarray().astype(float), path)

    def read_tiff_frame(path, index):
        if cache_tiff_frames:
            return read_tiff_frame_cached(path, index)
        with tifffile.TiffFile(path) as tif:
            return correct_detector_frame(tif.pages[index].asarray().astype(float), path)

    def coadd_closest_frames(site, channel, target_time):
        frame_count = frames_to_coadd[channel]
        cadence = channel_cadence_seconds[channel]
        # Rank frames from every stack together, keeping their actual timestamps.
        candidates = []
        for path, stack_start, _stack_end, page_count in stack_catalog[site][channel]:
            if page_count < 1:
                continue
            center = min(page_count - 1, max(0, round((target_time - stack_start).total_seconds() / cadence)))
            for index in range(max(0, center - frame_count), min(page_count, center + frame_count + 1)):
                frame_time = stack_start + dt.timedelta(seconds=index * cadence)
                candidates.append((abs(frame_time - target_time), frame_time, path, index))
        if len(candidates) < frame_count:
            raise ValueError(f'Only {len(candidates)} {site} {channel} frames available for {target_time.isoformat()} UTC; need {frame_count}')
        selected = sorted(candidates, key=lambda item: (item[0], item[1], item[2], item[3]))[:frame_count]
        selected.sort(key=lambda item: item[1])

        images = [read_tiff_frame(path, index) for _offset, _time, path, index in selected]
        filenames = [Path(path).name for _offset, _time, path, _index in selected]
        indices = [index for _offset, _time, _path, index in selected]
        frame_times = [frame_time for _offset, frame_time, _path, _index in selected]
        return np.mean(images, axis=0), filenames, indices, frame_times

    def estimate_background(image, elevation):
        mask = physical_offsky_mask(
            elevation, edge_buffer_px=background_edge_buffer_px
        )
        background, sigma, _values = estimate_scalar_background(image, mask)
        return background, sigma

    def denoise_image(image, invalid_mask, background, sigma, max_shifts):
        if not enable_wavelet_denoising:
            output = image.astype(float).copy()
            output[invalid_mask] = np.nan
            return output
        filled = np.where(invalid_mask | ~np.isfinite(image), background, image)
        output = cycle_spin(
            filled, func=denoise_wavelet, max_shifts=max_shifts,
            func_kw={'sigma': sigma, 'method': 'BayesShrink', 'mode': 'soft', 'rescale_sigma': True},
            workers=1, channel_axis=None,
        )
        output[invalid_mask] = np.nan
        return output

    def regrid_channel(image, lat, lon, coordinate_valid, precomputed=None):
        if use_precomputed_regridding and precomputed is not None:
            source_values = image[coordinate_valid]
            inside = precomputed['inside']
            vertices = precomputed['vertices'][inside]
            vertex_values = source_values[vertices]
            output = np.full(grid_targets.shape[0], np.nan)
            usable = np.all(np.isfinite(vertex_values), axis=1)
            inside_indices = np.flatnonzero(inside)
            output[inside_indices[usable]] = np.einsum(
                'ni,ni->n', vertex_values[usable], precomputed['weights'][inside][usable]
            )
            return output.reshape(gridlat.shape)
        valid = coordinate_valid & np.isfinite(image)
        # Rebuild points only if the image contains additional invalid pixels.
        use_points = np.column_stack((lon[valid], lat[valid]))
        values = image[valid]
        return griddata(use_points, values, grid_targets, method='linear').reshape(gridlat.shape)

    def finite_percentile(image, percentile=99.5):
        values = np.asarray(image)[np.isfinite(image)]
        if values.size == 0:
            raise ValueError('Cannot calculate a percentile from an all-NaN image')
        return np.percentile(values, percentile)

    print('Calibration factors (R s/count):')
    for site in sites:
        print(f"  {site}: {site_config[site]['calibration_r_s_per_count']}")
    print('Exposure times (s):', dict(EXPOSURE_TIME_S_BY_COLOR))

    site_codes = {'ARV': 1, 'VEE': 2, 'BVR': 3}

    def process_channel(site, channel, target_time):
        channel_lat, channel_lon, coordinate_valid, _points = channel_starmaps_by_site[site][channel]
        image, filenames, indices, frame_times = coadd_closest_frames(site, channel, target_time)
        if image.shape != channel_lat.shape:
            raise ValueError(f'{site} {channel} image/starmap shape mismatch: {image.shape} vs {channel_lat.shape}')
        native_skymap = (
            red_skymaps_by_site[site] if channel == 'red' else green_skymaps_by_site[site]
        )
        background, sigma = estimate_background(image, native_skymap['elev'])
        prepared = denoise_image(
            image, ~coordinate_valid, background, sigma, wavelet_max_shifts[channel]
        )
        regridded = regrid_channel(
            prepared, channel_lat, channel_lon, coordinate_valid,
            precomputed_regridders[site][channel],
        )
        calibration = site_config[site]['calibration_r_s_per_count'][channel]
        exposure = site_config[site]['exposure_seconds'][channel]
        rayleighs = (regridded - background) / exposure * calibration
        metadata = {
            'files': filenames, 'indices': indices, 'frame_times': frame_times,
            'background_counts': background, 'sigma_counts': sigma,
        }
        return rayleighs, metadata

    def invert_site(site, target_time, collect_diagnostics=False):
        red, red_metadata = process_channel(site, 'red', target_time)
        green, green_metadata = process_channel(site, 'green', target_time)
        red = red[::decimation, ::decimation]
        green = green[::decimation, ::decimation]
        red_finite = np.isfinite(red)
        green_finite = np.isfinite(green)
        positive_rg = red_finite & green_finite & (red > 0) & (green > 0)
        lookup = lookup_by_site[site]
        red_input = np.where(positive_rg, red, np.nan)
        green_input = np.where(positive_rg, green, np.nan)
        q, e0 = calculate_E0_Q_v2_RGonly(
            red_input, green_input, None, lookup, minE0=150,
            checkagreement=False, generous=False, plot=False,
        )
        sigp, sigh = (calculate_Sig(
            q, e0, lookup_by_site[site], generous=False, plot=False
        ) if calculate_conductances else (None, None))
        diagnostics = None
        if collect_diagnostics:
            observed_ratio = np.full(red.shape, np.nan)
            observed_ratio[positive_rg] = red[positive_rg] / green[positive_rg]
            lookup_red = lookup['redmat'] - lookup['redbright_airglow'][0][0]
            lookup_green = lookup['greenmat'] - lookup['greenbright_airglow'][0][0]
            lookup_ratio = np.divide(
                lookup_red, lookup_green,
                out=np.full_like(lookup_red, np.nan, dtype=float),
                where=np.isfinite(lookup_green) & (lookup_green != 0),
            )
            ratio_min, ratio_max = np.nanmin(lookup_ratio), np.nanmax(lookup_ratio)
            ratio_in_lookup = positive_rg & (observed_ratio >= ratio_min) & (observed_ratio <= ratio_max)
            diagnostics = {
                'red_finite': red_finite, 'green_finite': green_finite,
                'positive_rg': positive_rg, 'ratio_in_lookup': ratio_in_lookup,
                'q_finite': np.isfinite(q), 'e0_finite': np.isfinite(e0),
                'sigp_finite': np.isfinite(sigp) if sigp is not None else None,
                'sigh_finite': np.isfinite(sigh) if sigh is not None else None,
                'observed_ratio': observed_ratio,
                'observed_red': red, 'observed_green': green,
                'lookup_ratio_bounds': (ratio_min, ratio_max),
            }
        return {
            'q': q, 'e0': e0, 'sigp': sigp, 'sigh': sigh,
            'valid': np.isfinite(q) | np.isfinite(e0),
            'red_metadata': red_metadata, 'green_metadata': green_metadata,
            'diagnostics': diagnostics,
        }

    site_distance_km = {}
    for site in sites:
        north = (decgridlat - site_config[site]['latitude']) * 111.0
        east = ((decgridlon - site_config[site]['longitude']) * 111.0
                * np.cos(np.deg2rad(decgridlat)))
        site_distance_km[site] = np.hypot(north, east)

    # Ownership depends only on fixed camera geometry, never on a frame's brightness
    # or inversion success. The same owner keeps every pixel throughout the series.
    site_geometric_coverage = {
        site: (
            precomputed_regridders[site]['red']['inside']
            & precomputed_regridders[site]['green']['inside']
        ).reshape(gridlat.shape)[::decimation, ::decimation]
        for site in sites
    }
    owner_site = fixed_camera_ownership(site_geometric_coverage, site_distance_km, site_codes)


    def combine_site_products(site_products):
        return combine_owned_products(
            site_products, owner_site, site_codes,
            calculate_conductances=calculate_conductances,
        )

    site_executor = ThreadPoolExecutor(max_workers=len(sites), thread_name_prefix='gneiss-site')

    def process_time(target_time, collect_diagnostics=False):
        if parallel_sites:
            futures = {
                site: site_executor.submit(invert_site, site, target_time, collect_diagnostics)
                for site in sites
            }
            site_products = {site: futures[site].result() for site in sites}
        else:
            site_products = {
                site: invert_site(site, target_time, collect_diagnostics)
                for site in sites
            }
        combined = combine_site_products(site_products)
        return {'time': target_time, 'sites': site_products, 'combined': combined}

    def processing_signature():
        return json.dumps({
            'version': 1, 'frames_to_coadd': frames_to_coadd,
            'selection': 'nearest_frames_across_stacks',
            'background_edge_buffer_px': background_edge_buffer_px,
            'background_elevation_max_deg': 0,
            'wavelet': enable_wavelet_denoising, 'wavelet_max_shifts': wavelet_max_shifts,
            'exposure': {site: site_config[site]['exposure_seconds'] for site in sites},
            'calibration': {site: site_config[site]['calibration_r_s_per_count'] for site in sites},
            'starmaps': {site: {ch: [str(p) for p in site_starmap_files[site][ch]]
                               for ch in ('red', 'green')} for site in sites},
            'glow_root': str(glow_root), 'apex_reference_time': apex_reference_time,
            'calculate_conductances': calculate_conductances,
        }, sort_keys=True)

    def create_float_cube(group, name, shape):
        chunks = (1, min(shape[1], 128), min(shape[2], 128))
        return group.create_dataset(
            name, shape=shape, dtype='f4', chunks=chunks,
            compression='gzip', compression_opts=4, shuffle=True,
            fillvalue=np.nan,
        )

    def initialize_output(h5):
        nt = len(target_times)
        cube_shape = (nt, *decgridlat.shape)
        h5.attrs['format'] = 'gneiss_multisite_rg_inversion'
        h5.attrs['schema_version'] = '1.4'
        h5.attrs['processing_json'] = processing_signature()
        h5.attrs['storage_mode'] = 'combined_only'
        h5.attrs['ownership_method'] = OWNERSHIP_METHOD
        h5.attrs['date'] = date
        h5.attrs['start'] = start
        h5.attrs['end'] = end
        h5.attrs['step_seconds'] = step_seconds
        h5.attrs['apex_reference_time'] = f'{date}T{apex_reference_time}'
        h5.attrs['common_mapping_altitude_km'] = common_mapping_altitude_km
        h5.attrs['target_grid_spacing_km'] = target_grid_spacing_km
        h5.attrs['site_codes_json'] = json.dumps(site_codes)
        h5.attrs['calibration_json'] = json.dumps({
            site: site_config[site]['calibration_r_s_per_count'] for site in sites
        })
        h5.attrs['glow_params_json'] = json.dumps({
            site: lookup_by_site[site]['Params'][:8].tolist() for site in sites
        })
        h5.create_dataset('time_utc', data=np.asarray(
            [value.isoformat(timespec='microseconds') + 'Z' for value in target_times], dtype='S27'
        ))
        h5.create_dataset('completed', shape=(nt,), dtype='?')
        h5.create_dataset('gridlat', data=decgridlat.astype('f4'))
        h5.create_dataset('gridlon', data=decgridlon.astype('f4'))
        h5.create_dataset('owner_site', data=owner_site)
        h5['owner_site'].attrs['description'] = (
            'Fixed geometric camera owner; 0 means outside all red/green footpoints. '
            'Ownership does not change when that camera has invalid data.'
        )
        combined = h5.create_group('combined')
        create_float_cube(combined, 'q_mW_m2', cube_shape)
        create_float_cube(combined, 'e0_eV', cube_shape)
        combined.create_dataset(
            'source_site', shape=cube_shape, dtype='u1',
            chunks=(1, min(cube_shape[1], 128), min(cube_shape[2], 128)),
            compression='gzip', compression_opts=4, shuffle=True,
        )
        combined.create_dataset(
            'ownership_count', shape=cube_shape, dtype='u1',
            chunks=(1, min(cube_shape[1], 128), min(cube_shape[2], 128)),
            compression='gzip', compression_opts=4, shuffle=True,
        )
        combined['source_site'].attrs['description'] = (
            'Camera supplying a valid combined Q/E0 value; 0 means no valid owner value.'
        )
        combined['ownership_count'].attrs['description'] = (
            'Number of independently valid site inversions, including nonowners; '
            'this count does not imply that the fixed owner has a valid value.'
        )
        if calculate_conductances:
            create_float_cube(combined, 'sigp_S', cube_shape)
            create_float_cube(combined, 'sigh_S', cube_shape)
        h5['gridlat'].attrs['coordinate_system'] = 'geodetic'
        h5['gridlat'].attrs['units'] = 'degrees_north'
        h5['gridlon'].attrs['coordinate_system'] = 'geodetic'
        h5['gridlon'].attrs['units'] = 'degrees_east'
        combined['q_mW_m2'].attrs['units'] = 'mW m-2'
        combined['e0_eV'].attrs['units'] = 'eV'
        if calculate_conductances:
            combined['sigp_S'].attrs['units'] = 'S'
            combined['sigh_S'].attrs['units'] = 'S'

    def validate_output_ownership(h5):
        expected_processing = processing_signature()
        compatible_processing = [expected_processing]
        for previous_selection in ('single_covering_stack', 'single_stack_nearest_fallback'):
            previous_processing = json.loads(expected_processing)
            previous_processing['selection'] = previous_selection
            compatible_processing.append(json.dumps(previous_processing, sort_keys=True))
        if (h5.attrs.get('format') != 'gneiss_multisite_rg_inversion'
                or h5.attrs.get('processing_json') not in compatible_processing):
            raise ValueError('Existing RG output uses old or different processing settings; use a new output path or set overwrite_output=True')
        expected_times = np.asarray([t.isoformat(timespec='microseconds') + 'Z' for t in target_times], dtype='S27')
        if 'time_utc' not in h5 or not np.array_equal(h5['time_utc'][:], expected_times):
            raise ValueError('Existing output has different UTC timestamps')
        for key, expected in (('gridlat', decgridlat), ('gridlon', decgridlon)):
            if key not in h5 or not np.array_equal(h5[key][:], expected.astype('f4')):
                raise ValueError(f'Existing output has different {key} coordinates')
        if h5.attrs.get('ownership_method') != OWNERSHIP_METHOD or 'owner_site' not in h5:
            raise ValueError(
                'Existing output uses a different ownership rule. Use a new output file '
                'or set overwrite_output=True to recompute with fixed camera ownership.'
            )
        if not np.array_equal(h5['owner_site'][:], owner_site):
            raise ValueError('Existing output has a different fixed camera ownership map')


    def prepare_output_processing(h5):
        validate_output_ownership(h5)
        if h5.attrs.get('processing_json') != processing_signature():
            # Completed values from a single-stack selector must be recomputed.
            h5['completed'][:] = False
            h5.flush()
            h5.attrs['processing_json'] = processing_signature()
            h5.flush()


    def write_time_result(h5, index, result):
        combined = result['combined']
        h5['combined/q_mW_m2'][index] = combined['q'].astype('f4')
        h5['combined/e0_eV'][index] = combined['e0'].astype('f4')
        h5['combined/source_site'][index] = combined['source_site']
        h5['combined/ownership_count'][index] = combined['ownership_count']
        if calculate_conductances:
            h5['combined/sigp_S'][index] = combined['sigp'].astype('f4')
            h5['combined/sigh_S'][index] = combined['sigh'].astype('f4')
        h5['completed'][index] = True
        h5.flush()

    if save_results:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        if overwrite_output and output_file.exists():
            output_file.unlink()
        with h5py.File(output_file, 'a') as h5:
            if 'completed' not in h5:
                initialize_output(h5)
            elif h5['completed'].shape != (len(target_times),):
                raise ValueError('Existing output has a different time dimension')
            elif h5['gridlat'].shape != decgridlat.shape:
                raise ValueError('Existing output has a different spatial grid')
            prepare_output_processing(h5)
            if calculate_conductances and ('combined/sigp_S' not in h5 or 'combined/sigh_S' not in h5):
                cube_shape = (len(target_times), *decgridlat.shape)
                combined = h5['combined']
                if 'sigp_S' not in combined:
                    create_float_cube(combined, 'sigp_S', cube_shape).attrs['units'] = 'S'
                if 'sigh_S' not in combined:
                    create_float_cube(combined, 'sigh_S', cube_shape).attrs['units'] = 'S'
                h5.attrs['schema_version'] = '1.4'
                h5['completed'][:] = False
                h5.flush()
                print('Added SigP/SigH datasets; recomputing existing time steps.')
            pending_jobs = [(i, t) for i, t in enumerate(target_times) if not bool(h5['completed'][i])]
            completed_count = len(target_times) - len(pending_jobs)
            workers = min(timestamp_workers, len(pending_jobs))
            print(f'Run: {start_datetime.isoformat()} to {end_datetime.isoformat()} UTC; '
                  f'cadence={step_seconds:g}s; workers={workers}; timestamps={len(target_times)}; '
                  f'already completed={completed_count}; output={output_file}', flush=True)
            series_started = time.perf_counter()
            if pending_jobs:
                state, sources = snapshot_rg_worker(globals())
                with closing(iter_rg_series(state, sources, pending_jobs, workers)) as results:
                    for index, result in results:
                        write_time_result(h5, index, result)
                        completed_count += 1
                        print(f'Completed [{completed_count}/{len(target_times)}] '
                              f'{result["time"].isoformat()} UTC; '
                              f'elapsed={time.perf_counter() - series_started:.1f}s', flush=True)
        print('Saved/resumed', output_file)

