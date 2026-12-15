"""Host-side fixed-bank refinement with the shared ELBO."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize


def refine(
    elbo, state, batch, noise, *, max_iterations=50, training=False, draw_weights=None
):
    """Run L-BFGS on one frozen bank, key and model state.

    Returns the candidate parameter tree and SciPy result. Adam moments are
    untouched. The caller can initialize fresh moments if resuming Adam.
    Set training=True to use the same model mode as Adam. Regardless of mode,
    the incoming model state is fixed and no trial state is committed.
    Weights follow ``ELBO.evaluate`` and remain fixed across all trials.
    """
    flat, unpack = ravel_pytree(state.parameters)
    options = {} if draw_weights is None else {"draw_weights": draw_weights}

    def loss(vector):
        value, (metrics, _) = elbo.evaluate(
            unpack(vector),
            state.model_state,
            batch,
            noise,
            state.key,
            training=training,
            **options,
        )
        return value, metrics["vi_valid"]

    evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True))

    def objective(vector):
        (value, valid), gradient = evaluate(jnp.asarray(vector, dtype=flat.dtype))
        value, valid, gradient = jax.device_get((value, valid, gradient))
        if not valid or not np.isfinite(gradient).all():
            return np.inf, np.zeros_like(vector)
        return float(value), np.asarray(gradient, dtype=np.float64)

    start, _ = objective(flat)
    if not np.isfinite(start):
        raise ValueError("Cannot refine an invalid initial ELBO.")
    result = minimize(
        objective,
        np.asarray(flat, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iterations},
    )
    # SciPy returns the score at result.x from our guarded objective.
    candidate = (
        unpack(jnp.asarray(result.x, flat.dtype))
        if result.fun <= start
        else state.parameters
    )
    return candidate, result
