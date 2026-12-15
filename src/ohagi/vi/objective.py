"""Sampled ELBO over the shared OHAGI optimizer and training state."""

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ohagi._utils.tree import tree_all_finite, tree_select
from ohagi.training.engine import TrainState
from ohagi.training.steps import optimizer_step

from ._weights import mean_over_draws, normalize_weights
from .gaussian import Gaussian


class Draw(NamedTuple):
    """Per-row log likelihood, eligibility, next model state and scalar diagnostics."""

    log_likelihood: Any
    eligible: Any
    state: Any
    metrics: dict


@dataclass(frozen=True)
class ELBO:
    """Negative ELBO per observation, using a population size supplied by caller."""

    posterior: Gaussian
    objective: Any
    population: int
    analytic_kl: bool = False

    def __post_init__(self):
        if self.population < 1:
            raise ValueError("Population size must be positive.")

    @classmethod
    def from_log_likelihood(
        cls, posterior, log_likelihood, population, *, analytic_kl=False
    ):
        """Wrap a stateless ``log_likelihood(params, batch)`` returning one value per row."""

        def objective(params, state, batch, key, training):
            return Draw(log_likelihood(params, batch), True, state, {})

        return cls(posterior, objective, population, analytic_kl=analytic_kl)

    def evaluate(
        self,
        parameters,
        model_state,
        batch,
        noise,
        key,
        *,
        training=False,
        draw_weights=None,
    ):
        """Evaluate a fixed bank with optional weights or ``batch['vi_weights']``.

        Draws share the incoming model state. Weights do not mask eligibility.
        ``vi_valid`` includes finiteness of the reduced objective. Optimizer
        steps check derivatives and candidate state separately.
        """
        _check_noise(noise, self.posterior.dimension)
        weights = batch.get("vi_weights") if draw_weights is None else draw_weights
        normalized, weights_valid = _objective_weights(weights, noise)
        count = batch["inputs"].shape[0]
        mask = jnp.asarray(batch.get("mask", jnp.ones(count, bool)), dtype=bool)
        if mask.shape != (count,):
            raise ValueError("Expected one mask value per row.")
        real_rows = mask.sum()
        divisor = jnp.maximum(real_rows, 1)

        def one(args):
            eps, draw_key = args
            realized, ratio = self.posterior.realize(
                parameters, eps, analytic_kl=self.analytic_kl
            )
            draw = self.objective(realized, model_state, batch, draw_key, training)
            terms = jnp.asarray(draw.log_likelihood)
            if terms.shape != mask.shape:
                raise ValueError(
                    "The draw objective must return one log likelihood per row."
                )
            valid = jnp.all(~mask | (draw.eligible & jnp.isfinite(terms)))
            valid &= tree_all_finite((ratio, draw.state))
            likelihood = jnp.where(mask, terms, 0).sum() / divisor
            return -likelihood + ratio / self.population, (
                valid,
                draw.state,
                draw.metrics,
                ratio,
            )

        loss, (valid, states, metrics, ratios) = jax.lax.map(
            one, (noise, jax.random.split(key, noise.shape[0]))
        )
        exact_kl = self.posterior.analytic_kl(parameters) if self.analytic_kl else 0
        average = lambda value: mean_over_draws(value, normalized)
        loss = average(loss) + exact_kl / self.population
        diagnostics = {
            **jax.tree_util.tree_map(average, metrics),
            "vi_invalid_draws": (~valid).sum(),
            "vi_valid": (real_rows > 0)
            & jnp.all(valid)
            & weights_valid
            & jnp.isfinite(loss),
            "vi_kl": average(ratios) + exact_kl,
        }
        return loss, (
            diagnostics,
            jax.tree_util.tree_map(lambda v: v[0], states),
        )


def _check_noise(noise, dimension):
    if noise.ndim != 2 or noise.shape[0] == 0 or noise.shape[1] != dimension:
        raise ValueError("Expected a nonempty bank with the posterior dimension.")


def _objective_weights(weights, noise):
    if weights is None:
        return None, jnp.asarray(True)
    return normalize_weights(weights, noise.shape[0], noise.dtype)


def initialize(
    posterior, optimizer, key, *, model_state=None, scale=0.1, init_params=None
):
    """Create a checkpoint-compatible state with fresh Adam moments."""
    params = posterior.initial_parameters(scale) if init_params is None else init_params
    return TrainState(
        params,
        {} if model_state is None else model_state,
        optimizer.init(params),
        key,
        jnp.asarray(0, jnp.int32),
    )


def make_step(elbo, optimizer):
    """Build an EpochPlan-compatible update. Bank noise is supplied in each batch."""

    def objective(parameters, state, batch, key):
        return elbo.evaluate(
            parameters, state, batch, batch["vi_noise"], key, training=True
        )

    differentiate = jax.value_and_grad(objective, has_aux=True)

    def step(state, batch):
        next_key, key = jax.random.split(state.key)
        (loss, (metrics, candidate)), gradients = differentiate(
            state.parameters, state.model_state, batch, key
        )
        valid = metrics["vi_valid"] & tree_all_finite(gradients)
        params, opt_state, accepted = optimizer_step(
            state.parameters,
            state.optimizer_state,
            gradients,
            optimizer,
            valid=valid,
            update_fn=_apply_vi_updates,
            check_candidate_finite=True,
        )
        return TrainState(
            params,
            tree_select(accepted, candidate, state.model_state),
            opt_state,
            next_key,
            state.step + accepted.astype(jnp.int32),
        ), {
            **metrics,
            "loss": loss,
            "update_accepted": accepted,
        }

    return step


def _apply_vi_updates(parameters, updates):
    # Adam's bias correction can promote an update under x64. Preserve the
    # carried posterior dtype for mixed-precision frontends and JAX scans.
    return jax.tree_util.tree_map(
        lambda value, update: (value + update).astype(value.dtype), parameters, updates
    )


def model_objective(model, log_likelihood):
    """Adapt ProjectedModel (including projection=None) to a per-row likelihood.

    The likelihood returns (row log likelihoods, scalar metrics). It receives
    the usual complete outputs and must keep masked inputs numerically safe.
    """

    def objective(params, state, batch, key, training):
        outputs, new_state = model.apply(
            params,
            state,
            batch["inputs"],
            context=batch.get("theta"),
            key=key,
            training=training,
        )
        values, metrics = log_likelihood(outputs, batch)
        eligible = outputs["dual_valid"] & metrics.get("gradient_valid", True)
        return Draw(values, eligible, new_state, metrics)

    return objective
