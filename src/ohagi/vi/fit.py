"""Defaulted VI fitting and prediction for OHAGI-compatible models."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from ohagi.training.steps import Adam

from .bank import _normal_draws
from .gaussian import Block, Gaussian
from .objective import ELBO, model_objective
from .predict import Predictive, sample_parameters
from .svi import SVI, SVIRunResult


@dataclass(frozen=True)
class VIFit:
    """A fitted posterior and its model, with explicit predictive sampling."""

    result: SVIRunResult
    posterior: Gaussian
    model: Any

    @property
    def state(self):
        """Return the resumable OHAGI training state."""
        return self.result.state

    @property
    def params(self):
        """Return the variational and jointly fitted deterministic parameters."""
        return self.result.params

    @property
    def losses(self):
        """Return the per-step negative ELBO values."""
        return self.result.losses

    @property
    def metrics(self):
        """Return per-step validity and objective diagnostics."""
        return self.result.metrics

    def sample_parameters(self, *, num_samples=100, seed=0):
        """Draw transformed parameters, matching prediction for the same seed."""
        _, draw_key = jax.random.split(jax.random.key(seed))
        noise = _normal_draws(draw_key, self.posterior, self.params, num_samples)
        return sample_parameters(self.posterior, self.params, noise)

    def save(self, metadata_path, *, example_input, context=None, framework=None):
        """Save this posterior and its portable prediction graph."""
        from ohagi.serialization import save_vi

        return save_vi(
            metadata_path,
            self,
            example_input=example_input,
            context=context,
            framework=framework,
        )

    def predict(
        self,
        inputs,
        *,
        context=None,
        num_samples=100,
        seed=0,
        observation=None,
        feasibility=None,
    ):
        """Predict with posterior draws, optionally adding noise or testing feasibility."""
        batch = {"inputs": jnp.atleast_2d(inputs)}
        if context is not None:
            batch["theta"] = jnp.asarray(context)
        predictive = Predictive(
            self.model, self.posterior, num_samples, observation, feasibility
        )
        return predictive(jax.random.key(seed), self.state, batch)


def fit(
    model,
    inputs,
    targets=None,
    *,
    params,
    context=None,
    model_state=None,
    blocks=None,
    train_remaining=False,
    num_steps=300,
    num_particles=4,
    learning_rate=0.003,
    initial_scale=0.025,
    noise_scale=1.0,
    seed=0,
    log_likelihood=None,
    analytic_kl=True,
    init_state=None,
    noise=None,
    draw_weights=None,
):
    """Fit a projected or unconstrained model using one fixed data batch.

    Default to independent Normal uncertainty on floating leaves and a unit
    Gaussian observation model on projected outputs. Use ``blocks`` to
    select specific leaves. Supply ``log_likelihood(outputs, batch)`` for
    custom objectives, returning per-row terms and a metrics mapping.
    """
    inputs = jnp.asarray(inputs)
    if inputs.ndim != 2 or len(inputs) == 0:
        raise ValueError("VI inputs must be a nonempty (rows, features) array.")
    batch = {"inputs": inputs}
    if context is not None:
        batch["theta"] = jnp.asarray(context)
    if targets is not None:
        values = jnp.asarray(targets)
        batch["targets"] = values[:, None] if values.ndim == 1 else values
    if noise is not None:
        batch["vi_noise"] = jnp.asarray(noise)
    if draw_weights is not None:
        batch["vi_weights"] = jnp.asarray(draw_weights)
    if log_likelihood is None:
        if targets is None:
            raise ValueError("Provide targets or a per-row log_likelihood.")
        log_likelihood = gaussian_likelihood(noise_scale)
    selection = _all_floating(params) if blocks is None else tuple(blocks)
    posterior = Gaussian(params, selection, train_remaining=train_remaining)
    elbo = ELBO(
        posterior, model_objective(model, log_likelihood), len(inputs), analytic_kl
    )
    svi = SVI(optim=Adam(learning_rate), loss=elbo, num_particles=num_particles)
    result = svi.run(
        jax.random.key(seed),
        num_steps,
        batch,
        init_state=init_state,
        model_state=model_state,
        scale=initial_scale,
    )
    return VIFit(result, posterior, model)


def _all_floating(params):
    indices = tuple(
        i
        for i, leaf in enumerate(jax.tree_util.tree_leaves(params))
        if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating) and jnp.size(leaf)
    )
    return (Block(indices),)


def gaussian_likelihood(noise_scale=1.0):
    """Build a per-row Gaussian log likelihood up to a fixed constant."""
    if noise_scale <= 0 or not jnp.isfinite(noise_scale):
        raise ValueError("noise_scale must be finite and positive.")

    def likelihood(outputs, batch):
        values, targets = outputs["projected"], batch["targets"]
        if values.shape != targets.shape:
            raise ValueError("Targets must match the projected output shape.")
        residual = values - targets
        return -0.5 * ((residual / noise_scale) ** 2).sum(axis=1), {}

    return likelihood
