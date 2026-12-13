from importlib import metadata as _metadata

from .vectorized_tmm_dispersive_multistack import coh_vec_tmm_disp_mstack as coh_tmm
from .vectorized_incoherent_tmm import inc_vec_tmm_disp_lstack as inc_tmm

from .plotting_helper import plot_stacks

from . import materials

try:
    __version__ = _metadata.version("tmm-fast")
except _metadata.PackageNotFoundError:
    # A source checkout can be imported before it has been built or installed.
    __version__ = "0+unknown"
