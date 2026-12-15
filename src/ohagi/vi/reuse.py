"""Accepted-iterate projection starts for host-driven SAA."""

from collections import OrderedDict
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Start(NamedTuple):
    """Multiplier starts for the public differentiable projection API."""

    equalities: Any
    inequalities: Any


class ProjectionCache:
    """Bounded cache ordered by last acceptance, scoped to model and geometry.

    Keys must include stable input content and sample identity. Set scope to
    a new fingerprint when the model, solver settings or bank mapping changes.
    Reading or evaluating a trial never publishes a candidate.
    """

    def __init__(self, capacity=128):
        if capacity < 1:
            raise ValueError("Capacity must be positive.")
        self.capacity = capacity
        self.scope: Any = None
        self.entries: OrderedDict = OrderedDict()

    def reset(self, scope):
        """Invalidate entries when the caller's compatibility token changes."""
        if scope != self.scope:
            self.entries.clear()
            self.scope = scope

    def get(self, identity):
        """Return an accepted multiplier start or None for the cold path."""
        return self.entries.get(identity) if identity is not None else None

    def nearest(self, identity, distance):
        """Look up a candidate for a new draw by a caller's host-side distance.

        The distance must compare retained keys to the new key and return
        infinity for incompatible inputs. This lookup never mutates the cache.
        """
        if identity is None or not self.entries:
            return None
        candidate, cost = min(
            ((key, distance(key, identity)) for key in self.entries),
            key=lambda item: item[1],
        )
        return self.get(candidate) if np.isfinite(cost) else None

    def accept(self, identity, start):
        """Publish a verified start after the caller accepts the optimizer trial."""
        if identity is None:
            return
        self.entries[identity] = Start(*(np.array(x, copy=True) for x in start))
        self.entries.move_to_end(identity)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)

    @property
    def bytes(self):
        """Storage for the cached multiplier arrays."""
        return sum(x.nbytes for start in self.entries.values() for x in start)


def kkt_certificate(
    equalities, inequalities, inequality_duals, stationarity, *, tolerance
):
    """Check per-row KKT residuals for ``h=0`` and ``g<=0`` at a candidate.

    Supply the stationarity residual of the actual projection objective. The
    final axis lists constraints or primal coordinates and may be empty.
    Multipliers use the nonnegative convention for ``g<=0``. Use a finite
    tolerance. Nonfinite inequalities cannot pass both primal feasibility
    and complementarity.
    """
    return (
        jnp.all(jnp.abs(equalities) <= tolerance, axis=-1)
        & jnp.all(inequalities <= tolerance, axis=-1)
        & jnp.all(inequality_duals >= -tolerance, axis=-1)
        & jnp.all(jnp.abs(inequalities * inequality_duals) <= tolerance, axis=-1)
        & jnp.all(jnp.abs(stationarity) <= tolerance, axis=-1)
    )


def corrected_projection(
    backend, target, context, cold, *, start=None, verify, predictor=None
):
    """Correct a cached or predicted start using public PURIN differentiation.

    Verify receives the projected result and must test original-problem KKT
    residuals. The caller must reject a false final verdict. Predictor is an
    optional backend capability that returns multiplier starts only. This
    function never publishes cache entries and never bypasses the solve.
    The backend must produce the same solution for the same inputs, including
    in its differentiated forward pass.
    """

    def solve(initial):
        eq, iq = jax.tree_util.tree_map(jax.lax.stop_gradient, initial)
        return backend.project_training(
            target, context, multipliers_eq=eq, multipliers_ineq=iq
        )

    def solve_cold():
        result = solve(cold)
        return result, verify(result)

    if start is None:
        result, valid = solve_cold()
        return result, valid, jax.numpy.asarray(False)

    initial = start if predictor is None else predictor(start, target, context)
    probe = jax.tree_util.tree_map(jax.lax.stop_gradient, solve(initial))
    warm_valid = verify(probe)
    # A rejected custom VJP need not be valid even with zero cotangents.
    # Differentiate only the chosen correcting solve.
    result, valid = jax.lax.cond(
        warm_valid, lambda: (solve(initial), warm_valid), solve_cold
    )
    return result, valid, ~warm_valid
