# JumpLVM

JumpLVM is a JAX implementation of a Gaussian-process latent-variable model that
jointly infers a low-dimensional neural population state and whether its dynamics
are continuous or fragmented (jumps). The repository contains the model source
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
python -m pip install .
```

Allow approximately 5 minutes for installation.

### Linux NVIDIA GPU

To use CUDA on Linux, install the package with the appropriate JAX CUDA extra:

```bash
# CUDA 13; requires a sufficiently recent NVIDIA driver
python -m pip install . "jax[cuda13]"

# Or, for older supported drivers:
python -m pip install . "jax[cuda12]"
```

Verify the JAX version and available devices:

```bash
python -c "import jax; print(jax.__version__); print(jax.devices())"
```

See the official [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for current driver and hardware requirements.

## Usage

Here's a quick example of how to use the package:

```python
import numpy as np
import jax.numpy as jnp
import jax.random as jr
import jlvm
import matplotlib.pyplot as plt

# initialize model
n_neuron = 30
model=jlvm.PoissonGPLVMJump1D(n_neuron,n_latent_bin=100,movement_variance=0.5,tuning_lengthscale=10.) # can modify the hyperparameters

#### additional hyperparameters and their default values
# param_prior_std=1 (L2 penalty of the weights)
# p_move_to_jump=0.01 (Transition probability from continuous to fragmented dynamics)
# p_jump_to_move=0.01 (Transition probability from fragmented to continuous dynamics)
# w_init_mean=0, w_init_variance=1 (mean and variance of the Gaussian initialization of the basis weights)

# simulate some data

T = 1000
state_l, spk = model.sample(T)
y = spk # data for fitting is n_time x n_neuron; binned spike counts

# fit the model
em_res=model.fit_em(y,key=jr.PRNGKey(3),
                    n_iter=20,
                      log_posterior_init=None,ma_neuron=None,ma_latent=None,n_time_per_chunk=10000
                   )

# monitor training
plt.plot(em_res['log_marginal_l'])

# to decode (potentially) new data
decode_res = model.decode_latent(y)

### useful variables:

# tuning curves
model.tuning # n_neuron x n_latent_bin

# latent posterior
decode_res['posterior_latent_marg'] # n_time x n_latent_bin
# dynamics posterior
decode_res['posterior_dynamics_marg'] # n_time x 2

# jump probability
decode_res['posterior_dynamics_marg'][:,1]
# continuous probability = 1 - jump probability
decode_res['posterior_dynamics_marg'][:,0]

# posterior transition probability, p(x_k+1|x_k,O_1:T), x: latent or dynamics, O: observations (spikes)
decode_res['p_transition_latent'] # n_latent_bin x n_latent_bin
decode_res['p_transition_dynamics'] # n_dynamics x n_dynamics


# after fitting one can also decode without temporal dynamics, using Naive Bayes
decode_res_nb = model.decode_latent_naive_bayes(y)

# NB latent posterior
decode_res_nb['posterior_latent']

# Order the neurons based on latent tuning
import jlvm.utils as ut
sort_to_return = ut.post_fit_sort_neuron(em_res) # em_res is from model.fit_em, or constructed from: em_res = {'tuning':model_fit.tuning}
argsort = sort_to_return['argsort'] # this can be used to order the neurons for rasterplots
```

## Demonstration on simulated data

The demonstration of fitting simulated data is in
[`notebooks/jumplvm_simulation_demo.ipynb`](notebooks/jumplvm_simulation_demo.ipynb).
The complete notebook took approximately 12 minutes on CPU. For one
figure-scale simulated dataset (50 neurons and 10,000 time bins), simulation,
a 20-iteration JumpLVM fit, and post-fit processing took 14.4 seconds on an
NVIDIA A100 GPU; the model fit itself took 9.4 seconds.

## License

JumpLVM is released under the [MIT License](LICENSE).

## Movement variance in version 0.2.0

`movement_variance` is the positive Gaussian step variance in latent bins squared per time bin. The continuous transition weights are proportional to `exp(-distance² / (2 * movement_variance))` and normalized over destination bins. On a multidimensional grid each axis can have its own variance.

Earlier versions interpreted the same argument as a kernel width. To reproduce an earlier fit from a script, configuration or table, use `movement_variance = old_width**2 / 2` for each value. The default changed from 1 to 0.5 and the broad simulation setting from 30 to 450. Saved model objects convert their stored movement parameters when loaded. Explicit arguments passed to those objects use the new units. This conversion applies only to the built-in latent random walk.
