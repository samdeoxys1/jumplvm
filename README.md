# JumpLVM

JumpLVM is a JAX implementation of a Gaussian-process latent-variable model that
jointly infers a low-dimensional neural population state and whether its dynamics
are continuous or fragmented (a jump). The repository contains the model source
and a tutorial that reproduces the simulation workflow used for
manuscript Figure 1 and Figure S1.

## Installation

Python 3.10 or newer is required. A CPU is sufficient for the demonstration.

```bash
git clone https://github.com/samdeoxys1/JumpLVM.git
cd JumpLVM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[demo]"
```

### Linux NVIDIA GPU

To use CUDA on Linux, install the package with the appropriate JAX CUDA extra:

```bash
# CUDA 13; requires a sufficiently recent NVIDIA driver
python -m pip install ".[demo]" "jax[cuda13]"

# Or, for older supported drivers:
python -m pip install ".[demo]" "jax[cuda12]"
```

Verify the JAX version and available devices:

```bash
python -c "import jax; print(jax.__version__); print(jax.devices())"
```

See the official [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for current driver and hardware requirements.

### Apple GPU

Use CPU execution on macOS.

## Run the demonstration

Open and run `notebooks/jumplvm_simulation_demo.ipynb`, or execute it from the
command line:

```bash
jupyter nbconvert \
  --to notebook \
  --execute notebooks/jumplvm_simulation_demo.ipynb \
  --output jumplvm_simulation_demo.executed.ipynb \
  --ExecutePreprocessor.timeout=3600
```

The notebook simulates 50 neurons over 10,000 time bins and 100 latent bins. It
fits:

- JumpLVM and an LVM without jump dynamics on the same jump-generated data;
- a no-jump fit with movement variance 30;
- JumpLVM on an independently generated continuous-only dataset.

To compare with the known simulated latent, fitted latent bins are permuted after
fitting. The notebook shows tuning after permutation and after one M-step with
the posterior held fixed. For the continuous-only control, cleanup precedes the
display permutation and does not use ground truth.

## Data

No external dataset is required. The notebook simulates both datasets in memory.

## Validated environment

The notebook was executed on July 27, 2026, on the CPU of a Linux cluster node
with:

- Python 3.12.5;
- JAX 0.4.28 and JAXLIB 0.4.28.dev20240710;
- JAXopt 0.8.2 and Optax 0.2.2;
- NumPy 1.26.4 and UMAP-learn 0.5.7.

The CPU run took approximately 12 minutes. Runtime depends on the available CPU
or GPU.

## License

JumpLVM is released under the [MIT License](LICENSE).
