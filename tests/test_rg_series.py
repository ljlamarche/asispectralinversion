"""RG batch regressions: real solver/spawn, TIFF selection, and HDF5 resume."""
import ast
import datetime as dt
import functools
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import tifffile

from asi_shared.detector import correct_detector_frame
from asispectralinversion.inversion import calculate_E0_Q_v2_RGonly, calculate_Sig
from asispectralinversion.ownership import OWNERSHIP_METHOD, combine_owned_products
from asispectralinversion.rg_series import snapshot_rg_worker, iter_rg_series
from asispectralinversion.rgb_series import FUNCTIONS, STATE_KEYS
from test_inversion_lookup import inversion_case

SCRIPT = Path(__file__).resolve().parents[1] / 'gneiss_rg.py'


@functools.lru_cache(maxsize=1)
def definitions():
    return {node.name: node for node in ast.walk(ast.parse(SCRIPT.read_text()))
            if isinstance(node, ast.FunctionDef)}


def namespace():
    ns = dict(np=np, dt=dt, Path=Path, functools=functools, tifffile=tifffile,
              correct_detector_frame=correct_detector_frame, json=json,
              calculate_E0_Q_v2_RGonly=calculate_E0_Q_v2_RGonly, calculate_Sig=calculate_Sig,
              combine_owned_products=combine_owned_products, OWNERSHIP_METHOD=OWNERSHIP_METHOD,
              tiff_frame_cache_size=8, cache_tiff_frames=False)
    nodes = list(definitions().values())
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), 'exec'), ns)
    return ns


def process_channel(site, channel, target_time):
    # Real RG inversion, with deterministic preprocessed observations.
    return observations[0 if channel == 'red' else 1] * (1 + target_time.second / 100), {}


class TestRGSeries(unittest.TestCase):
    def test_cross_stack_and_channel_coaddition(self):
        ns = namespace()
        start = dt.datetime(2026, 2, 10, 10)
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for name, offset in (('first', 0), ('second', 100)):
                path = Path(directory) / f'{name}.tif'
                with tifffile.TiffWriter(path) as tif:
                    for i in range(5):
                        tif.write(np.full((2, 3), i + offset, dtype='uint16'))
                paths.append(str(path))
            ns.update(frames_to_coadd={'red': 1, 'green': 3}, channel_cadence_seconds={'red': 1, 'green': 1},
                      stack_catalog={'ARV': {c: [(paths[0], start, start + dt.timedelta(seconds=4), 5),
                                                 (paths[1], start + dt.timedelta(seconds=4), start + dt.timedelta(seconds=8), 5)]
                                            for c in ('red', 'green')}})
            target = start + dt.timedelta(seconds=4)
            red, files, indices, _ = ns['coadd_closest_frames']('ARV', 'red', target)
            self.assertEqual(len(indices), 1)
            green, files, indices, _ = ns['coadd_closest_frames']('ARV', 'green', target)
            self.assertEqual(len(indices), 3)
            self.assertEqual(set(files), {'first.tif', 'second.tif'})
            np.testing.assert_array_equal(green, np.full((2, 3), (3 + 4 + 100) / 3))
            green, files, indices, times = ns['coadd_closest_frames']('ARV', 'green', start + dt.timedelta(seconds=9))
            self.assertEqual(indices, [2, 3, 4])
            self.assertEqual(set(files), {'second.tif'})
            self.assertEqual(times[-1], start + dt.timedelta(seconds=8))
            ns['stack_catalog']['ARV']['green'] = []
            with self.assertRaisesRegex(ValueError, 'Only 0 ARV green frames available'):
                ns['coadd_closest_frames']('ARV', 'green', target)

    def test_vee_green_gap_uses_nearest_frames_across_files(self):
        ns = namespace()
        start = dt.datetime(2026, 2, 10, 10, 16, 2)
        ns.update(frames_to_coadd={'green': 3}, channel_cadence_seconds={'green': .3},
                  stack_catalog={'VEE': {'green': [
                      ('previous.tiff', start, start + dt.timedelta(seconds=179.7), 600),
                      ('next.tiff', start + dt.timedelta(seconds=180), start + dt.timedelta(seconds=359.7), 600)]}},
                  read_tiff_frame=lambda path, index: np.full((2, 3), index))
        target = dt.datetime(2026, 2, 10, 10, 19, 1, 800000)
        image, files, indices, times = ns['coadd_closest_frames']('VEE', 'green', target)
        self.assertEqual(indices, [598, 599, 0])
        self.assertEqual(files, ['previous.tiff', 'previous.tiff', 'next.tiff'])
        self.assertEqual(times, [target + dt.timedelta(seconds=x) for x in (-.4, -.1, .2)])
        np.testing.assert_array_equal(image, np.full((2, 3), (598 + 599) / 3))
        # A target inside the next stack still draws a nearer frame from the old one.
        _, files, indices, _ = ns['coadd_closest_frames']('VEE', 'green', target + dt.timedelta(seconds=.2))
        self.assertEqual(files, ['previous.tiff', 'next.tiff', 'next.tiff'])
        self.assertEqual(indices, [599, 0, 1])
        # Short individual stacks may jointly supply the requested count.
        ns['stack_catalog']['VEE']['green'] = [
            ('a.tiff', start, start, 1),
            ('b.tiff', start + dt.timedelta(seconds=.3), start + dt.timedelta(seconds=.6), 2)]
        _, files, indices, _ = ns['coadd_closest_frames']('VEE', 'green', start + dt.timedelta(seconds=.3))
        self.assertEqual(files, ['a.tiff', 'b.tiff', 'b.tiff'])
        self.assertEqual(indices, [0, 0, 1])

    def test_resume_recomputes_single_stack_results(self):
        ns = self.output_namespace()
        for selection in ('single_covering_stack', 'single_stack_nearest_fallback'):
            with h5py.File('rg-resume.h5', 'w', driver='core', backing_store=False) as h5:
                ns['initialize_output'](h5)
                h5['completed'][:] = True
                legacy = json.loads(h5.attrs['processing_json'])
                legacy['selection'] = selection
                h5.attrs['processing_json'] = json.dumps(legacy, sort_keys=True)
                ns['prepare_output_processing'](h5)
                self.assertFalse(h5['completed'][0])
                self.assertEqual(h5.attrs['processing_json'], ns['processing_signature']())
                h5['completed'][:] = True
                ns['prepare_output_processing'](h5)
                self.assertTrue(h5['completed'][0])

    def test_snapshot_spawn_matches_real_rg_solver(self):
        ns = namespace()
        lookup, observations = inversion_case()
        ns.update({key: None for key in STATE_KEYS if key not in ns})
        ns.update(sites=('ARV', 'VEE'), site_codes={'ARV': 1, 'VEE': 2},
                  owner_site=np.array([[1, 2, 1], [2, 0, 1]], dtype='u1'),
                  lookup_by_site={'ARV': lookup, 'VEE': lookup}, decimation=1,
                  calculate_conductances=False, observations=observations,
                  red_skymaps_by_site={'ARV': {'elev': np.ones((2, 3))}},
                  green_skymaps_by_site={'ARV': {'elev': np.ones((2, 3))}},
                  process_channel=process_channel)
        state, sources = snapshot_rg_worker(ns)
        state['observations'] = observations
        jobs = [(i, dt.datetime(2026, 2, 10, 10, 24, i)) for i in (1, 4)]
        serial = dict(iter_rg_series(state, sources, jobs, 1))
        parallel = dict(iter_rg_series(state, sources, jobs, 2))
        for i, target in jobs:
            q, e0 = calculate_E0_Q_v2_RGonly(observations[0]*(1+i/100), observations[1]*(1+i/100),
                                           None, lookup, checkagreement=False, plot=False)
            q[1, 1] = e0[1, 1] = np.nan
            np.testing.assert_array_equal(serial[i]['combined']['q'], q)
            np.testing.assert_array_equal(serial[i]['combined']['e0'], e0)
            for key in serial[i]['combined']:
                np.testing.assert_array_equal(serial[i]['combined'][key], parallel[i]['combined'][key])

    def output_namespace(self):
        ns = namespace()
        ns.update(sites=('ARV',), site_codes={'ARV': 1}, owner_site=np.ones((2, 3), dtype='u1'),
                  target_times=[dt.datetime(2026, 2, 10, 10, 19, 55, 500000)],
                  date='20260210', start='10:19:55.500', end='10:19:55.500', step_seconds=.9,
                  apex_reference_time='10:24:00', common_mapping_altitude_km=110., target_grid_spacing_km=2.,
                  decgridlat=np.ones((2, 3))*67, decgridlon=np.ones((2, 3))*-146,
                  site_config={'ARV': {'calibration_r_s_per_count': {'red': 2, 'green': 3}, 'exposure_seconds': {'red': .9, 'green': .3}}},
                  lookup_by_site={'ARV': {'Params': np.arange(8)}},
                  site_starmap_files={'ARV': {'red': ['az', 'el'], 'green': ['az', 'el']}},
                  glow_root=Path('/glow'), frames_to_coadd={'red': 1, 'green': 3},
                  background_edge_buffer_px=50, enable_wavelet_denoising=True,
                  wavelet_max_shifts={'red': 3, 'green': 3}, calculate_conductances=True)
        return ns

    def test_hdf5_write_resume_and_stale_rejection(self):
        ns = self.output_namespace()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'rg.h5'
            with h5py.File(path, 'w') as h5:
                ns['initialize_output'](h5)
                ns['validate_output_ownership'](h5)
                products = {k: np.ones((2, 3)) for k in ('q', 'e0', 'sigp', 'sigh', 'source_site', 'ownership_count')}
                products['e0'][0, 0] = np.nan
                ns['write_time_result'](h5, 0, {'combined': products})
            with h5py.File(path, 'r+') as h5:
                ns['validate_output_ownership'](h5)
                legacy = json.loads(h5.attrs['processing_json'])
                legacy['selection'] = 'single_covering_stack'
                h5.attrs['processing_json'] = json.dumps(legacy, sort_keys=True)
                ns['validate_output_ownership'](h5)
                self.assertTrue(h5['completed'][0])
                self.assertEqual(h5['time_utc'][0], b'2026-02-10T10:19:55.500000Z')
                self.assertEqual(h5['combined/q_mW_m2'][0, 0, 0], 1)
                self.assertTrue(np.isnan(h5['combined/e0_eV'][0, 0, 0]))
                ns['frames_to_coadd']['red'] = 3
                with self.assertRaisesRegex(ValueError, 'old or different processing'):
                    ns['validate_output_ownership'](h5)
                ns['frames_to_coadd']['red'] = 1
                h5['gridlon'][0, 0] += 1
                with self.assertRaisesRegex(ValueError, 'gridlon'):
                    ns['validate_output_ownership'](h5)
                h5['gridlon'][0, 0] -= 1
                ns['target_times'][0] += dt.timedelta(microseconds=1)
                with self.assertRaisesRegex(ValueError, 'timestamps'):
                    ns['validate_output_ownership'](h5)

    def test_notebook_batch_function_parity(self):
        nb = json.loads(SCRIPT.with_suffix('.ipynb').read_text())
        notebook_defs = {n.name: n for c in nb['cells'] if c['cell_type']=='code'
                         for n in ast.parse(''.join(c['source'])).body if isinstance(n, ast.FunctionDef)}
        for name in (*FUNCTIONS, 'parse_utc', 'initialize_output', 'validate_output_ownership', 'prepare_output_processing', 'write_time_result'):
            self.assertEqual(ast.dump(definitions()[name]), ast.dump(notebook_defs[name]), name)


if __name__ == '__main__':
    unittest.main()
