"""RG snapshots for the shared spawn-safe timestamp executor.

Only the parent writes HDF5. Snapshot the notebook's executed functions so the
batch and interactive workflows use the same RG solver and image processing.
"""
import inspect
import textwrap

from .inversion import calculate_E0_Q_v2_RGonly, calculate_Sig
from .rgb_series import FUNCTIONS, STATE_KEYS, iter_rgb_series

iter_rg_series = iter_rgb_series


def snapshot_rg_worker(namespace):
    keys = tuple(key for key in STATE_KEYS if key != 'blue_catalogs')
    state = {key: namespace[key] for key in keys}
    state.update(calculate_E0_Q_v2_RGonly=calculate_E0_Q_v2_RGonly,
                 calculate_Sig=calculate_Sig)
    for color in ('red', 'green'):
        key = f'{color}_skymaps_by_site'
        state[key] = {site: {'elev': value['elev']}
                      for site, value in namespace[key].items()}
    try:
        sources = [textwrap.dedent(inspect.getsource(namespace[name])) for name in FUNCTIONS]
    except (OSError, TypeError) as exc:
        raise RuntimeError('Cannot capture RG worker functions; rerun the notebook setup cells') from exc
    return state, sources
