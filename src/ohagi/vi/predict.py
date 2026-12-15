"""Posterior and predictive summaries with an explicit observation model."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from .bank import _normal_draws


@dataclass(frozen=True)
class Predictive:
    """Run an OHAGI model conditioned on draws from a fitted posterior."""

    model: Any
    posterior: Any
    num_samples: int = 100
    observation: Any = None
    feasibility: Any = None

    def __post_init__(self):
        if self.num_samples < 1:
            raise ValueError("num_samples must be positive.")

    def __call__(self, rng_key, state, batch, *, noise=None):
        """Return latent model outputs and optional observation/feasibility draws."""
        if noise is None:
            rng_key, noise_key = jax.random.split(rng_key)
            noise = _normal_draws(
                noise_key, self.posterior, state.parameters, self.num_samples
            )
        return predict(
            self.posterior,
            state,
            self.model,
            batch,
            noise,
            rng_key,
            observation=self.observation,
            feasibility=self.feasibility,
        )


def sample_parameters(posterior, parameters, noise):
    """Sample transformed parameter trees with a leading draw dimension."""
    return jax.lax.map(lambda eps: posterior.realize(parameters, eps)[0], noise)


def sample_latent(posterior, parameters, noise):
    """Sample untransformed coordinates, returning one array per Gaussian block."""
    return jax.lax.map(lambda eps: posterior.latent_blocks(parameters, eps), noise)


def summary(samples, mass=0.95, *, targets=None, mask=None):
    """Return equal-tail intervals, mean, SD and optional held-out diagnostics."""
    if not 0 < mass < 1 or len(samples) == 0:
        raise ValueError("Need nonempty draws and an interval mass in (0, 1).")
    tail = (1.0 - mass) / 2
    low, high = jnp.quantile(samples, jnp.asarray([tail, 1 - tail]), axis=0)
    result = {
        "mean": jnp.mean(samples, axis=0),
        "sd": jnp.std(samples, axis=0),
        "lower": low,
        "upper": high,
    }
    if targets is not None:
        targets = jnp.asarray(targets)
        weights = jnp.ones_like(targets, dtype=bool) if mask is None else mask
        weights = jnp.reshape(
            weights, weights.shape + (1,) * (targets.ndim - weights.ndim)
        )
        weights = jnp.broadcast_to(weights, targets.shape)
        count = jnp.where(weights.sum() > 0, weights.sum(), jnp.nan)
        result["coverage"] = (
            weights & (low <= targets) & (targets <= high)
        ).sum() / count
        result["width"] = jnp.where(weights, high - low, 0).sum() / count
    return result


def predict(
    posterior, state, model, batch, noise, key, *, observation=None, feasibility=None
):
    """Return complete outputs per draw, with optional observations and feasibility.

    The feasibility callback receives (outputs, batch) and checks original
    constraints. Projection eligibility and feasibility are distinct.
    """

    def one(args):
        eps, draw_key = args
        outputs, observation_key = _predict_draw(
            posterior, state, model, batch, eps, draw_key
        )
        result = {"outputs": outputs}
        if observation is not None:
            result["observations"] = observation(outputs, observation_key)
        if feasibility is not None:
            result["feasible"] = feasibility(outputs, batch)
        return result

    return jax.lax.map(one, (noise, jax.random.split(key, len(noise))))


def _predict_draw(posterior, state, model, batch, noise, key):
    apply_key, observation_key = jax.random.split(key)
    params, _ = posterior.realize(state.parameters, noise)
    outputs, _ = model.apply(
        params,
        state.model_state,
        batch["inputs"],
        context=batch.get("theta"),
        key=apply_key,
        training=False,
    )
    return outputs, observation_key
