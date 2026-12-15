"""Fixed nested normal banks for sample-average approximation."""

from dataclasses import dataclass, replace

import jax


def _normal_draws(key, posterior, params, size):
    dtype = params["gaussian"][0][0].dtype
    return jax.random.normal(key, (size, posterior.dimension), dtype=dtype)


@dataclass(frozen=True)
class SampleBank:
    """Counter-based draws with a stable prefix and a separate audit stream."""

    seed: int
    size: int

    def __post_init__(self):
        if self.size < 1 or self.size >= 2**32:
            raise ValueError("Bank size must be in [1, 2**32).")

    def grow(self, size):
        """Return a larger stage without changing existing sample identities."""
        if size < self.size:
            raise ValueError("A nested bank cannot shrink.")
        return replace(self, size=size)

    def draws(self, dimension, dtype, *, audit=False):
        """Generate deterministic normal draws indexed by stable integer IDs."""
        key = jax.random.fold_in(jax.random.PRNGKey(self.seed), int(audit))
        keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(
            jax.numpy.arange(self.size, dtype=jax.numpy.uint32)
        )
        return jax.vmap(lambda k: jax.random.normal(k, (dimension,), dtype))(keys)
