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
The complete notebook took approximately 12 minutes on CPU. For one
figure-scale simulated dataset (50 neurons and 10,000 time bins), simulation,
a 20-iteration JumpLVM fit, and post-fit processing took 14.4 seconds on an
NVIDIA A100-SXM4-80GB GPU; the model fit itself took 9.4 seconds.

## License

JumpLVM is released under the [MIT License](LICENSE).
