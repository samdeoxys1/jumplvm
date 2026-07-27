"""JumpLVM: latent-variable models with continuous and fragmented dynamics."""

__version__ = "0.1.0" 

# Import specific classes for convenience
from jlvm.core import (
    AbstractGPLVM1D, PoissonGPLVM1D, GaussianGPLVM1D,  # Latent-only models
    AbstractGPLVMJump1D, PoissonGPLVMJump1D, GaussianGPLVMJump1D  # Models with dynamics
)

from jlvm.core_2d import (
    AbstractGPLVMJump2D, PoissonGPLVMJump2D, GaussianGPLVMJump2D  # 2D/ND models with dynamics
)

from jlvm.supervised_analysis.get_tuning_supervised import (
    get_tuning_supervised,
)
from jlvm.supervised_analysis.xarray_wrappers import (
    tuning_flat_to_xr,
    latent_time_series_to_xr,
    supervised_tuning_views,
)
from jlvm.analysis_helper import (
    align_latent_bins_to_truth,
    refit_tuning_with_fixed_posterior,
)

# Common modules remain available as attributes of the package. Optional
# analysis modules can still be imported explicitly without slowing or
# broadening the default public API.
from . import (
    analysis_helper,
    core,
    core_2d,
    distance_analysis,
    plot_helper,
    utils,
)
