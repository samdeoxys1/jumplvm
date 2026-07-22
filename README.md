# JumpLVM

JumpLVM is a JAX implementation of a Gaussian-process latent-variable model that
jointly infers a low-dimensional neural population state and whether its dynamics
are continuous or fragmented (a jump). The repository contains the model source
and a self-contained simulated-data demonstration intended for peer review.

The numerical implementation is unchanged from manuscript source commit
`29c294119081605f99b81ccdf78d414f3b52e532`. Only the public package namespace
and packaging metadata were changed for this release.

## Installation

Python 3.12 or newer is recommended. A CPU is sufficient for the demonstration.

```bash
git clone https://github.com/samdeoxys1/JumpLVM.git
cd JumpLVM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[demo]"
```

The package places a lower bound, but no exact or upper pin, on JAX. This lets
`pip` select a current CPU wheel for the host platform. Exact versions used for
the retained reviewer run are reported below.

### Linux NVIDIA GPU

JAX provides CUDA-enabled wheels for Linux. In a fresh environment, install the
package and the appropriate JAX CUDA extra in one transaction:

```bash
# CUDA 13; requires a sufficiently recent NVIDIA driver
python -m pip install ".[demo]" "jax[cuda13]"

# Or, for older supported drivers:
python -m pip install ".[demo]" "jax[cuda12]"
```

Verify that JAX sees the intended backend:

```bash
python -c "import jax; print(jax.__version__); print(jax.devices())"
```

See the official [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for current driver and hardware requirements. CUDA execution has not been tested
as part of this reviewer release.

### Apple GPU

The supported macOS reviewer path is CPU execution. Apple's `jax-metal` plugin
is experimental and is not a package dependency. The demo does not require
Metal, and this release does not claim Apple-GPU compatibility.

## Run the demonstration

Open and run `notebooks/jumplvm_simulation_demo.ipynb`, or execute it from a
fresh process:

```bash
jupyter nbconvert \
  --to notebook \
  --execute notebooks/jumplvm_simulation_demo.ipynb \
  --output jumplvm_simulation_demo.executed.ipynb \
  --ExecutePreprocessor.timeout=3600
```

The notebook generates all data internally. It uses distinct fixed seeds for
data generation and model initialization, directly fits the models without
hyperparameter selection, and reports:

- visual recovery of simulated tuning, latent trajectory, and dynamics;
- comparison with a continuous-only GPLVM, PCA, and UMAP;
- a check on an independently simulated no-jump dataset.

PCA and UMAP are descriptive embedding baselines, not dynamical models. The
notebook is a deterministic demonstration of the core implementation on
synthetic data; it is not intended to reproduce individual manuscript figures
or to provide an inferential benchmark across datasets. The expected result is
the same qualitative level shown in the retained notebook outputs: the
posterior latent trajectory follows the simulated trajectory, fragmented-state
probability follows the simulated state, and the no-jump fit keeps most
fragmented-state probability close to zero.

## Data

No external dataset is required. The notebook simulates both datasets in
memory. The repository therefore contains no manuscript data or animal data.

## Validated environment

The retained notebook was executed successfully on the CPU of an Apple-silicon
Mac with:

- macOS 26.4 arm64 and Python 3.12.13;
- JAX 0.11.0 and JAXLIB 0.11.0;
- JAXopt 0.8.5 and Optax 0.2.8;
- NumPy 2.4.6 and UMAP-learn 0.5.12.

The complete notebook took approximately 96 seconds. Its three model fits took
about 31 seconds, 9 seconds, and 30 seconds, respectively. A clean non-editable
installation took 45 seconds with a warm package cache; download time will vary
with the network. Importing `jlvm` from outside the source checkout was also
verified. Linux CUDA, Windows, and Apple Metal were not tested for this release.

## License

JumpLVM is released under the [MIT License](LICENSE).
