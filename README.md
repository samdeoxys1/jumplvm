# JumpLVM

JumpLVM is a JAX implementation of a Gaussian-process latent-variable model that
jointly infers a low-dimensional neural population state and whether its dynamics
are continuous or fragmented (a jump). The repository contains the model source
and a tutorial that reproduces the simulation workflow used for
manuscript Figure 1 and Figure S1.

## Installation

Python 3.10 or newer is required. A CPU is sufficient for the demonstration.

```bash
git clone https://github.com/samdeoxys1/jumplvm.git
cd jumplvm
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[demo]"
```

Allow approximately 5 minutes for installation.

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

## Demonstration on simulated data

The demonstration of fitting simulated data is in
[`notebooks/jumplvm_simulation_demo.ipynb`](notebooks/jumplvm_simulation_demo.ipynb).
On the validated CPU environment below, the complete notebook took approximately
12 minutes. A JumpLVM fit on one of the simulated datasets took approximately
5 minutes.

## Validated environment

The notebook was executed on July 27, 2026, on the CPU of a Linux cluster node
with:

- Python 3.12.5;
- JAX 0.4.28 and JAXLIB 0.4.28.dev20240710;
- JAXopt 0.8.2 and Optax 0.2.2;
- NumPy 1.26.4 and UMAP-learn 0.5.7.

## License

JumpLVM is released under the [MIT License](LICENSE).
