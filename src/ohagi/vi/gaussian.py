"""Gaussian posterior families over explicitly selected PyTree leaves."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, log, pi
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class NormalPrior:
    """Independent Normal coordinates in a flattened latent block."""

    mean: Any = 0.0
    scale: Any = 1.0

    def __post_init__(self):
        mean = _prior_array(self.mean)
        scale = _prior_array(self.scale)
        if np.any(scale <= 0):
            raise ValueError("Normal prior scale must be positive.")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "scale", scale)


@dataclass(frozen=True)
class Block:
    """Select flattened JAX leaf indices. A transform maps a flat latent vector."""

    leaves: tuple[int, ...]
    full_covariance: bool = False
    transform: Callable | None = None
    log_abs_det: Callable | None = None
    log_prior: Callable | None = None
    normal_prior: NormalPrior | None = None

    def __post_init__(self):
        if not self.leaves or len(set(self.leaves)) != len(self.leaves):
            raise ValueError("Each block must select distinct leaves.")
        if self.normal_prior is not None and self.log_prior is not None:
            raise ValueError("Use either a latent Normal prior or a custom log prior.")
        if self.log_abs_det is not None and (
            self.transform is None or self.log_prior is None
        ):
            raise ValueError("A transformed density needs a transform and a prior.")


class Gaussian:
    """Posterior layout bound to a latent template, using JAX leaf order.

    The default prior is standard normal in latent coordinates. Custom priors
    receive latent coordinates unless log_abs_det is supplied, in which case
    the prior receives transformed coordinates and the Jacobian is added.
    """

    def __init__(
        self, template: Any, blocks: tuple[Block, ...], *, train_remaining=False
    ):
        self.leaves, self.structure = jax.tree_util.tree_flatten(template)
        selected = [index for block in blocks for index in block.leaves]
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Select at least one leaf with no overlapping blocks.")
        if min(selected) < 0 or max(selected) >= len(self.leaves):
            raise ValueError("Selected index is outside the template.")
        self.blocks = tuple(blocks)
        self.widths = tuple(self._width(block) for block in blocks)
        self.dimension = sum(self.widths)
        self.deterministic = tuple(
            i
            for i, leaf in enumerate(self.leaves)
            if train_remaining and i not in selected and _floating(leaf)
        )

    def _width(self, block):
        leaves = [self.leaves[i] for i in block.leaves]
        if not all(_floating(leaf) and np.size(leaf) for leaf in leaves):
            raise ValueError("Selected leaves must be nonempty floating arrays.")
        size = sum(np.size(leaf) for leaf in leaves)
        if block.full_covariance and size > 64:
            raise ValueError("Full covariance is limited to 64 coordinates per block.")
        if block.normal_prior is not None:
            _validate_prior_width(block.normal_prior, size)
        return size

    def initial_parameters(self, scale=0.1):
        """Initialize means from the template and Cholesky diagonals to scale."""
        if not isfinite(scale) or scale <= 0:
            raise ValueError("Initial scale must be positive and finite.")
        return {
            "gaussian": tuple(
                self._initial_block(block, n, scale)
                for block, n in zip(self.blocks, self.widths)
            ),
            "deterministic": tuple(
                jnp.asarray(self.leaves[i]) for i in self.deterministic
            ),
        }

    def _initial_block(self, block, size, scale):
        mean = jnp.concatenate([jnp.ravel(self.leaves[i]) for i in block.leaves])
        return (
            mean,
            jnp.full_like(mean, log(scale)),
            jnp.zeros(
                size * (size - 1) // 2 if block.full_covariance else 0, mean.dtype
            ),
        )

    def realize(self, parameters, noise, *, analytic_kl=False):
        """Return one transformed tree and its sampled density ratio.

        With ``analytic_kl=True``, omit supported blocks from the ratio. Add
        ``analytic_kl(parameters)`` once when reducing the bank.
        """
        leaves = list(self.leaves)
        for i, value in zip(self.deterministic, parameters["deterministic"]):
            leaves[i] = value
        offset = 0
        ratio = jnp.asarray(0.0, dtype=noise.dtype)
        for block, size, values in zip(
            self.blocks, self.widths, parameters["gaussian"]
        ):
            sample = noise[offset : offset + size]
            transformed, contribution = _draw(
                block,
                values,
                sample,
                use_analytic=analytic_kl and block.log_prior is None,
            )
            ratio = ratio + contribution
            offset += size
            _unpack(leaves, block.leaves, transformed)
        return self.structure.unflatten(leaves), ratio

    def analytic_kl(self, parameters):
        """Return the exact KL contribution of latent Normal-prior blocks only.

        Custom priors are omitted. Keep their sampled contribution from
        ``realize(..., analytic_kl=True)`` in the objective.
        """
        return sum(
            (
                _normal_kl(block, values)
                for block, values in zip(self.blocks, parameters["gaussian"])
                if block.log_prior is None
            ),
            jnp.zeros((), parameters["gaussian"][0][0].dtype),
        )

    def latent_blocks(self, parameters, noise):
        """Return the untransformed flat vectors for one parameter draw."""
        parts = jnp.split(noise, np.cumsum(self.widths)[:-1].tolist())
        return tuple(
            _latent(block, values, part)[0]
            for block, values, part in zip(self.blocks, parameters["gaussian"], parts)
        )


def _floating(leaf):
    return jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating)


def _prior_array(value):
    array = np.array(value, dtype=float, copy=True)
    if array.ndim > 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("Normal priors require finite scalar or flat coordinates.")
    array.setflags(write=False)
    return array


def _validate_prior_width(prior, width):
    if any(array.size not in (1, width) for array in (prior.mean, prior.scale)):
        raise ValueError("Normal prior coordinates must broadcast to the block width.")


def _unpack(leaves, indices, values):
    offset = 0
    for i in indices:
        shape = np.shape(leaves[i])
        size = np.size(leaves[i])
        leaves[i] = (
            values[offset : offset + size]
            .reshape(shape)
            .astype(jnp.asarray(leaves[i]).dtype)
        )
        offset += size


def _latent(block, values, noise):
    mean, log_scale, lower = values
    noise = noise.astype(mean.dtype)
    latent = mean + jnp.exp(log_scale) * noise
    if block.full_covariance:
        indices = np.tril_indices(mean.size, k=-1)
        latent = (
            latent
            + jnp.zeros((mean.size, mean.size), mean.dtype).at[indices].set(lower)
            @ noise
        )
    return latent, noise


def _draw(block, values, noise, *, use_analytic=False):
    latent, noise = _latent(block, values, noise)
    mapped = latent if block.transform is None else jnp.asarray(block.transform(latent))
    if mapped.shape != latent.shape:
        raise ValueError("A block transform must preserve the flat shape.")
    if use_analytic:
        return mapped, jnp.zeros((), latent.dtype)
    return mapped, _normal(noise) - values[1].sum() - _prior_density(
        block, latent, mapped
    )


def _prior_density(block, latent, mapped):
    if block.log_abs_det is not None:
        return jnp.sum(block.log_prior(mapped)) + jnp.sum(block.log_abs_det(latent))
    if block.log_prior is not None:
        return jnp.sum(block.log_prior(latent))
    if block.normal_prior is None:
        return _normal(latent)
    mean, scale = _prior_coordinates(block, latent)
    return (
        _normal((latent - mean) / scale)
        - jnp.broadcast_to(jnp.log(scale), latent.shape).sum()
    )


def _prior_coordinates(block, template):
    prior = block.normal_prior
    mean, scale = (0.0, 1.0) if prior is None else (prior.mean, prior.scale)
    return jnp.asarray(mean, template.dtype), jnp.asarray(scale, template.dtype)


def _normal_kl(block, values):
    mean, log_scale, lower = values
    center, scale = _prior_coordinates(block, mean)
    log_ratio = 2 * (log_scale - jnp.log(scale))
    terms = jnp.expm1(log_ratio) - log_ratio + ((mean - center) / scale) ** 2
    if block.full_covariance:
        rows, _ = np.tril_indices(mean.size, k=-1)
        scale_per_row = jnp.broadcast_to(scale, mean.shape)[rows]
        return 0.5 * (terms.sum() + jnp.sum((lower / scale_per_row) ** 2))
    return 0.5 * terms.sum()


def _normal(value):
    return -0.5 * jnp.sum(value**2 + log(2 * pi))
