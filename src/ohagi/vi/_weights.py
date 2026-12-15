"""Normalize fixed quadrature weights for host and JIT VI objectives."""

import jax.numpy as jnp


def normalize_weights(weights, count, dtype):
    """Return a normalized vector and a JIT-compatible validity flag."""
    dtype = jnp.result_type(dtype, jnp.float32)
    if weights is None:
        return jnp.full((count,), 1 / count, dtype=dtype), jnp.asarray(True)
    values = jnp.asarray(weights, dtype=dtype)
    if values.shape != (count,):
        raise ValueError("Expected one draw weight per bank row.")
    usable = jnp.isfinite(values) & (values >= 0)
    safe = jnp.where(usable, values, 0)
    peak = safe.max()
    scaled = safe / jnp.where(peak > 0, peak, 1)
    # A nonzero bank has at least one scaled weight equal to one.
    return scaled / jnp.maximum(scaled.sum(), 1), usable.all() & (peak > 0)


def mean_over_draws(values, weights):
    """Apply weights on the draw axis and average any diagnostic components."""
    if weights is None:
        return jnp.mean(values)
    reduced = jnp.mean(values, axis=tuple(range(1, values.ndim)))
    return jnp.sum(reduced * weights)
