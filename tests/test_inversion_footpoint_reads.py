"""Check that the footpoint main loop reads only usable flight samples."""
import argparse
import ast
import datetime as dt
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


def test_skip_cube_reads_outside_flight_and_missing_footpoints(tmp_path):
    path = Path(__file__).parents[1] / 'inversion_footpoint.py'
    tree = ast.parse(path.read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('main', 'sample_nearest_cells', 'approximate_distance_km')]
    start = dt.datetime(2026, 2, 10, 10, 19)
    times = [start + dt.timedelta(seconds=i) for i in range(5)]
    lat = np.array([[65., 65.], [65.01, 65.01]])
    lon = np.array([[-147., -146.99], [-147., -146.99]])

    class TrackedCube:
        ndim = 3
        shape = (5, 2, 2)

        def __init__(self):
            self.reads = []

        def __getitem__(self, index):
            self.reads.append(index)
            assert index in (1, 3), 'Read a cube outside usable flight coverage'
            return np.full((2, 2), float(index))

    cube = TrackedCube()
    source = Mock()
    input_path = tmp_path / 'input.h5'
    input_path.touch()
    write = Mock()
    lookup = Mock(side_effect=[(65., -147.), (None, None), (65., -147.)])
    scope = dict(
        argparse=argparse, Path=Path, np=np, time=time, PROJECT_ROOT=tmp_path,
        DEFAULT_INPUT=input_path,
        load_config=Mock(return_value=SimpleNamespace(trajectory_397=input_path,
                                                     trajectory_398=input_path)),
        open_inversion=Mock(return_value=dict(source=source, time_indices=np.arange(5),
            times=times, gridlat=lat, gridlon=lon, mapping_altitude_km=110.,
            product_info={'q_mW_m2': ('energy_flux', 'mW m-2', 'Q')},
            products={'q_mW_m2': cube})),
        validate_grid=Mock(), grid_spacing_km=Mock(return_value=2.),
        trajectory_config_tuples=Mock(return_value=[('left', '397', '36.397', input_path)]),
        build_traj_lookup=Mock(return_value={}),
        rocket_time_window_datetimes=Mock(return_value=(times[1], times[3])),
        time_argument=lambda t: t.isoformat(), lookup_traj_position=lookup,
        lookup_traj_geodetic_position=Mock(return_value=(65., -147., 110.)),
        write_hdf5=write,
    )
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), scope)
    with patch('sys.argv', [str(path), '--rockets', '397', '--no-plot']):
        scope['main']()
    assert cube.reads == [1, 3]  # Inclusive flight boundaries; missing midpoint skipped.
    assert lookup.call_count == 3
    source.close.assert_called_once()
    result = write.call_args.args[-1]['397']['products']['q_mW_m2']
    np.testing.assert_allclose(result['value'], [np.nan, 1., np.nan, 3., np.nan], equal_nan=True)
    np.testing.assert_array_equal(result['cell_count'], [0, 4, 0, 4, 0])
    np.testing.assert_array_equal(result['outside_footpoint'], [True, False, True, False, True])
    assert write.call_args.args[2] == times  # Full output timeline is preserved.


def test_open_inversion_accepts_current_and_legacy_times(tmp_path):
    import h5py
    import pytest

    path = Path(__file__).parents[1] / 'inversion_footpoint.py'
    tree = ast.parse(path.read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('open_inversion', 'iso_to_datetime')]
    scope = dict(np=np, dt=dt, h5py=h5py,
                 PRODUCTS={'q_mW_m2': ('energy_flux', 'mW m-2', 'Q')})
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), scope)
    for keys in (('time_utc',), ('time_iso',), ('time_utc', 'time_iso'), ()):
        data_path = tmp_path / ('-'.join(keys) + '.h5')
        with h5py.File(data_path, 'w') as h5:
            h5['gridlat'] = [[65.]]
            h5['gridlon'] = [[-147.]]
            h5['completed'] = [True, False, True]
            h5.attrs['common_mapping_altitude_km'] = 110.
            h5.create_group('combined')['q_mW_m2'] = np.arange(3.).reshape(3, 1, 1)
            for key in keys:
                # Deliberately different legacy values verify time_utc precedence.
                hour = 10 if key == 'time_utc' else 9
                suffix = 'Z' if key == 'time_utc' else ''
                h5[key] = np.array([f'2026-02-10T{hour:02}:19:0{i}.123456{suffix}'
                                    for i in range(3)], dtype='S27')
        if not keys:
            with pytest.raises(ValueError, match='time_utc or time_iso'):
                scope['open_inversion'](data_path)
            continue
        result = scope['open_inversion'](data_path)
        try:
            hour = 10 if 'time_utc' in keys else 9
            assert result['times'] == [dt.datetime(2026, 2, 10, hour, 19, i, 123456) for i in (0, 2)]
            np.testing.assert_array_equal(result['time_indices'], [0, 2])
            assert isinstance(result['products']['q_mW_m2'], h5py.Dataset)
        finally:
            result['source'].close()
