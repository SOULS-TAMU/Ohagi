"""Stateless SVI facade over the native OHAGI training step."""

from dataclasses import dataclass, field
from functools import partial
from typing import Any, NamedTuple

import jax

from ohagi.training.engine import Engine, EpochPlan

from .bank import _normal_draws
from .objective import initialize, make_step


class SVIRunResult(NamedTuple):
    """Final variational parameters, resumable state, and per-step diagnostics."""

    params: Any
    state: Any
    losses: Any
    metrics: dict


@dataclass(frozen=True)
class SVI:
    """Fit an OHAGI ELBO with explicit, checkpoint-compatible state.

    The ELBO binds the model objective and variational posterior. Without
    ``batch['vi_noise']``, draw ``num_particles`` fresh base samples per update.
    A supplied bank and its optional ``vi_weights`` are used unchanged for SAA.
    """

    optim: Any
    loss: Any
    num_particles: int = 1
    _update: Any = field(init=False, repr=False, compare=False)
    _run_steps: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.num_particles < 1:
            raise ValueError("num_particles must be positive.")
        step = make_step(self.loss, self.optim)

        def update(state, batch):
            return step(state, self._batch(state, batch))

        object.__setattr__(self, "_update", jax.jit(update))

        @partial(jax.jit, static_argnames=("num_steps",))
        def run_steps(state, batch, *, num_steps):
            return jax.lax.scan(
                lambda carry, _: update(carry, batch), state, None, length=num_steps
            )

        object.__setattr__(self, "_run_steps", run_steps)

    def _batch(self, state, batch):
        if "vi_noise" in batch:
            return batch
        noise_key = jax.random.fold_in(state.key, 0x5649)
        noise = _normal_draws(
            noise_key, self.loss.posterior, state.parameters, self.num_particles
        )
        return {**batch, "vi_noise": noise}

    def init(self, rng_key, *, init_params=None, model_state=None, scale=0.1):
        """Initialize variational parameters and fresh optimizer moments."""
        return initialize(
            self.loss.posterior,
            self.optim,
            rng_key,
            init_params=init_params,
            model_state=model_state,
            scale=scale,
        )

    @staticmethod
    def get_params(state):
        """Extract variational and jointly fitted deterministic parameters."""
        return state.parameters

    def update(self, state, batch):
        """Take one optimizer step, returning the new state and scalar loss."""
        state, metrics = self.update_with_metrics(state, batch)
        return state, metrics["loss"]

    def update_with_metrics(self, state, batch):
        """Take one optimizer step and expose eligibility and other metrics."""
        return self._update(state, batch)

    def evaluate(self, state, batch):
        """Evaluate the loss without changing state or consuming its RNG key."""
        return self.evaluate_with_metrics(state, batch)["loss"]

    def evaluate_with_metrics(self, state, batch):
        """Evaluate in inference mode, including diagnostics for invalid draws."""
        batch = self._batch(state, batch)
        _, apply_key = jax.random.split(state.key)
        value, (metrics, _) = self.loss.evaluate(
            state.parameters, state.model_state, batch, batch["vi_noise"], apply_key
        )
        return {**metrics, "loss": value}

    def run(
        self,
        rng_key,
        num_steps,
        batch,
        *,
        init_state=None,
        init_params=None,
        model_state=None,
        scale=0.1,
    ):
        """Fit one fixed data batch, optionally resuming from a previous state.

        When resuming, the saved parameters, optimizer, model state and RNG
        take precedence over initialization arguments. Use ``update`` for a
        changing sequence of minibatches or SAA stages.
        """
        state = init_state
        if state is None:
            state = self.init(
                rng_key, init_params=init_params, model_state=model_state, scale=scale
            )
        plan = EpochPlan(
            state, batch, kernel=partial(self._run_steps, num_steps=num_steps)
        )
        result = Engine.execute(plan)
        return SVIRunResult(
            self.get_params(result.state),
            result.state,
            result.metrics["loss"],
            result.metrics,
        )
