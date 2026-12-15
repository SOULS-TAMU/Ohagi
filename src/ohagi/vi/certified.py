"""Host-driven projection reuse with explicit solution and pullback capabilities."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import numpy as np
from scipy.spatial import cKDTree

from ._weights import normalize_weights

_normalize_host_weights = jax.jit(normalize_weights, static_argnums=(1, 2))


class Solved(NamedTuple):
    """Packed solution rows, eligibility mask, and iterative solver work."""

    state: np.ndarray
    eligible: np.ndarray
    iterations: int
    padding: int = 0


@dataclass(frozen=True)
class Trial:
    """Evaluated projection and its projection-specific pullback context."""

    state: np.ndarray
    context: np.ndarray
    draws: np.ndarray
    identity: Any
    points: int


@dataclass(frozen=True)
class Accepted(Trial):
    """Snapshot explicitly promoted by the outer optimizer."""


@dataclass(frozen=True)
class FixedBlockSolver:
    """Run public prepared-solver callbacks on compacted fixed-size batches.

    Cold and warm callbacks return packed state, eligibility and per-row
    Newton counts. Shape padding repeats the last valid row and is not
    included in eligibility or Newton diagnostics.
    """

    size: int
    cold: Callable
    warm: Callable | None = None

    def __post_init__(self):
        if self.size < 1:
            raise ValueError("Projection block size must be positive.")

    def __call__(self, target, context, initial):
        if not len(target):
            raise ValueError("Projection block solver needs at least one row.")
        states, masks = [], []
        steps = 0
        use_warm = initial is not None and self.warm is not None
        for first in range(0, len(target), self.size):
            count = min(self.size, len(target) - first)
            rows = np.minimum(np.arange(first, first + self.size), len(target) - 1)
            args = (target[rows], context[rows])
            output = self.warm(*args, initial[rows]) if use_warm else self.cold(*args)
            state, mask, iterations = (np.asarray(x)[:count] for x in output)
            states.append(state)
            masks.append(mask)
            steps += int(iterations.sum())
        return Solved(
            np.concatenate(states),
            np.concatenate(masks),
            steps,
            -len(target) % self.size,
        )


@dataclass(frozen=True)
class CertifiedProjection:
    """Skip a solve only when the provider certifies the solution and branch.

    ``solve(target, context, initial)`` returns ``Solved``. It must run a
    verified cold or correcting solve. ``predict(previous, target, context,
    old_context)`` returns packed candidates and a boolean certificate per
    row. That certificate must check the original projection's KKT conditions
    and identify a branch on which the supplied derivative is valid, not just
    certify feasibility. ``adjoint(state, context, cotangent)`` returns target
    and context cotangents at the verified projection, not at the initializer.

    This is a host API, separate from the JAX multiplier adapter. Numerical
    solves, certificates and implicit differentiation belong to the provider.
    """

    solve: Callable
    adjoint: Callable
    predict: Callable | None = None
    max_cache_rows: int = 65536

    def accept(self, trial):
        """Take one bounded snapshot after the outer optimizer accepts a trial."""
        if trial.identity is None or len(trial.state) > self.max_cache_rows:
            return None
        arrays = tuple(
            np.array(x, copy=True) for x in (trial.state, trial.context, trial.draws)
        )
        for array in arrays:
            array.setflags(write=False)
        return Accepted(*arrays, trial.identity, trial.points)

    def evaluate(
        self,
        target,
        context,
        draws,
        *,
        identity=None,
        previous=None,
        mode="cold",
        scale=None,
    ):
        """Evaluate a draw-major batch with a prefix-stable sample bank.

        An identity certifies fixed input content/order, model structure,
        projection settings and a stable bank prefix. Use None if unknown.
        ``mode`` may be cold, cached, or predictor. Trials never publish a
        snapshot. Ineligible cold rows raise instead of silently changing VI.
        """
        if mode not in ("cold", "cached", "predictor"):
            raise ValueError("Unknown projection mode.")
        points, remainder = divmod(len(target), max(1, len(draws)))
        if not len(draws) or not points or remainder or len(target) != len(context):
            raise ValueError("Expected nonempty, aligned draw-major projection rows.")
        stats = {
            "projections": len(target),
            "solver_rows": 0,
            "newton_iterations": 0,
            "padded_rows": 0,
            "certified": 0,
            "cold_retries": 0,
            "new_draw_neighbors": 0,
        }
        usable = (
            identity is not None
            and isinstance(previous, Accepted)
            and (previous.identity == identity and previous.points == points)
        )
        if mode == "cold" or not usable:
            state = self._checked(target, context, stats)
        elif mode == "predictor" and self.predict is not None:
            state = self._predict(target, context, draws, previous, scale, stats)
        else:
            state = self._cached(target, context, previous, stats)
        return Trial(state, context, draws, identity, points), stats

    def backward(self, trial, cotangent):
        """Apply the provider's final-solution adjoint to an evaluated trial."""
        return self.adjoint(trial.state, trial.context, cotangent)

    def _checked(self, target, context, stats, initial=None):
        state, eligible, iterations, padding = self.solve(target, context, initial)
        stats["solver_rows"] += len(target)
        stats["newton_iterations"] += int(iterations)
        stats["padded_rows"] += int(padding)
        miss = ~_eligible(state, eligible)
        if not miss.any():
            return state
        if initial is None:
            raise ValueError("Cold projection returned an ineligible row.")
        stats["cold_retries"] += int(miss.sum())
        state = state.copy()
        state[miss] = self._checked(target[miss], context[miss], stats)
        return state

    def _cached(self, target, context, previous, stats):
        retained = min(len(previous.state), len(target))
        state = self._checked(
            target[:retained], context[:retained], stats, previous.state[:retained]
        )
        if retained == len(target):
            return state
        tail = self._checked(target[retained:], context[retained:], stats)
        return np.concatenate((state, tail), axis=0)

    def _predict(self, target, context, draws, previous, scale, stats):
        source = _source_rows(draws, previous, scale)
        state, certified = self.predict(
            previous.state[source], target, context, previous.context[source]
        )
        miss = ~_eligible(state, certified)
        stats["certified"] = len(target) - int(miss.sum())
        stats["new_draw_neighbors"] = max(0, len(target) - len(previous.state))
        if miss.any():
            state = state.copy()
            state[miss] = self._checked(target[miss], context[miss], stats, state[miss])
        return state


def _eligible(state, mask):
    return np.asarray(mask, dtype=bool) & np.isfinite(state).all(axis=1)


def _source_rows(draws, previous, scale):
    sample = np.arange(len(draws))
    retained = len(previous.draws)
    if len(draws) > retained:
        scale = 1 if scale is None else np.asarray(scale)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Nearest-draw scales must be finite and positive.")
        tree = cKDTree(previous.draws / scale)
        sample[retained:] = tree.query(draws[retained:] / scale)[1]
    return (sample[:, None] * previous.points + np.arange(previous.points)).ravel()


def make_host_objective(
    adapter, proposal, likelihood, regularizer, *, primal, per_draw=False
):
    """Compose a fixed-bank host VI objective and its exact-branch gradient.

    ``proposal(parameters, noise)`` returns draw-major targets, contexts and
    draws. ``likelihood(y, context, draws)`` returns a scalar *negative* data
    term already normalized for this objective. ``regularizer(parameters)``
    supplies the correspondingly normalized KL or other term. ``primal``
    extracts the projected primal array from the provider's packed state.
    With ``per_draw=True`` the likelihood instead returns a vector of negative
    data terms, and the evaluator accepts optional ``draw_weights``. The
    default is a uniform average. Weights do not mask projection eligibility.

    The callable returns (loss, gradient, trial, projection statistics). A
    caller may use the same bank for every line-search trial, then publish
    the returned trial through ``adapter.accept`` only on outer acceptance.
    """
    differentiate_data = _host_data_gradient(likelihood, per_draw)

    @jax.jit
    def forward(parameters, noise):
        return proposal(parameters, noise), regularizer(parameters)

    def evaluate(
        parameters,
        noise,
        *,
        identity=None,
        previous=None,
        mode="cold",
        scale=None,
        draw_weights=None,
    ):
        weights = _host_weights(noise, draw_weights, per_draw)
        (outputs, prior), propagate = jax.vjp(lambda p: forward(p, noise), parameters)
        targets, context, draws = map(np.asarray, outputs)
        trial, stats = adapter.evaluate(
            targets,
            context,
            draws,
            identity=identity,
            previous=previous,
            mode=mode,
            scale=scale,
        )
        data, (dy, dc, dd) = jax.device_get(
            differentiate_data(primal(trial.state), context, draws, weights)
        )
        dt, implicit_dc = adapter.backward(trial, dy)
        (gradient,) = propagate(
            ((dt, dc + implicit_dc, dd), np.asarray(1, dtype=prior.dtype))
        )
        value, gradient = jax.device_get((data + prior, gradient))
        if not np.isfinite(value) or not all(
            np.isfinite(g).all() for g in jax.tree_util.tree_leaves(gradient)
        ):
            raise ValueError(
                "Certified projection produced a nonfinite VI value or gradient."
            )
        return float(value), gradient, trial, stats

    return evaluate


def _host_data_gradient(likelihood, per_draw):
    def reduce(y, context, draws, weights):
        value = likelihood(y, context, draws)
        if per_draw:
            if value.shape != weights.shape:
                raise ValueError("Expected one negative data term per draw.")
            return (value * weights).sum()
        return value

    return jax.jit(jax.value_and_grad(reduce, argnums=(0, 1, 2)))


def _host_weights(noise, draw_weights, per_draw):
    if not per_draw:
        if draw_weights is not None:
            raise ValueError("Host draw weights require per_draw=True.")
        return None
    if not len(noise):
        raise ValueError("Expected a nonempty host draw bank.")
    weights, valid = jax.device_get(
        _normalize_host_weights(draw_weights, len(noise), noise.dtype)
    )
    if not valid:
        raise ValueError("Draw weights must be finite, nonnegative and not all zero.")
    return weights
