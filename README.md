# JumpLVM

JumpLVM is a JAX implementation of a Gaussian-process latent-variable model that
jointly infers a low-dimensional neural population state and whether its dynamics
are continuous or fragmented (a jump). The repository contains the model source
and a self-contained tutorial that reproduces the simulation workflow used for
manuscript Figure 1 and Figure S1.

This reviewer repository contains the core implementation together with
documented post-fit helpers, tests, and the simulation tutorial.

## Installation

Python 3.10 or newer is required. The retained tutorial was validated with
Python 3.12. A CPU is sufficient for the demonstration.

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

The notebook generates all data internally. It uses the fixed manuscript
simulation settings (50 neurons, 10,000 time bins, and 100 latent bins), uses
distinct seeds for data generation and model initialization, and directly fits
four predetermined models without hyperparameter selection:

- JumpLVM and an LVM without jump dynamics on the same jump-generated data;
- an additional fixed no-jump control with movement variance 30;
- JumpLVM on an independently generated continuous-only dataset.

PCA and UMAP are descriptive embedding baselines, not dynamical models. The
notebook also demonstrates the simulation-only post-fit latent-bin permutation
used to compare a fitted coordinate with known ground truth. The permutation is
not part of fitting or model selection. For each displayed fit, the notebook
shows tuning immediately after relabeling and after one additional tuning-only
update with the posterior held fixed. The latent and dynamics are not decoded
again after relabeling. The continuous-only control additionally demonstrates
a truth-blind cleanup: it constructs a transition from the raw fitted posterior
and population tuning, then re-decodes once in the original fitted coordinates.

## Data

No external dataset is required. The notebook simulates both datasets in
memory. The repository therefore contains no manuscript data or animal data.

## Validated environment

The retained four-fit notebook was executed end to end on July 27, 2026, on the
CPU of a Linux cluster node with:

- Python 3.12.5;
- JAX 0.4.28 and JAXLIB 0.4.28.dev20240710;
- JAXopt 0.8.2 and Optax 0.2.2;
- NumPy 1.26.4 and UMAP-learn 0.5.7.

The complete CPU run took approximately 12 minutes and produced all seven
Figure 1/Figure S1 outputs without a cell error or retained warning. Runtime
will depend on the CPU or GPU available. Windows and Apple Metal have not been
tested.

## License

JumpLVM is released under the [MIT License](LICENSE).
