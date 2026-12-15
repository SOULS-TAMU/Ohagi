"""Portable posterior inference alongside the ordinary OHAGI predictor."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from purin.execution.runtime import resolve_device

from ohagi._utils.portable import enable_export_precision, write_exported_program
from ohagi._utils.serialization import write_json
from ohagi.io.checkpoints import load_checkpoint, save_checkpoint
from ohagi.serialization._jax import (
    deserialize_exported,
    export_and_serialize,
)
from ohagi.serialization.metadata import FORMAT, read_model
from ohagi.vi.predict import _predict_draw

_FORMAT = "ohagi_variational_inference_v1"


def save_vi(
    metadata_path,
    fit,
    *,
    example_input,
    context=None,
    framework=None,
    platforms=("cpu",),
):
    """Add a fitted posterior to a model bundle, or create a VI-only bundle.

    The examples specify the exported input and optional context shape and
    dtype. The portable graph captures the model and parameter transforms,
    while the variational parameters and training state are saved separately.
    """
    path = Path(metadata_path).expanduser().resolve()
    data = (
        read_model(path, framework=framework)
        if path.exists()
        else {"format": FORMAT, "framework": framework or "custom"}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized, record = _export_posterior(fit, example_input, context, platforms)
    record["program"] = write_exported_program(
        serialized, {"sha256": hashlib.sha256(serialized).hexdigest()}, path.parent
    )
    directory = Path(mkdtemp(prefix="vi-state-", dir=path.parent))
    save_checkpoint(directory, fit.state)
    record["checkpoint"] = directory.name
    data["variational"] = record
    write_json(path, data)
    return path


def _export_posterior(fit, example, context, platforms):
    inputs = jnp.atleast_2d(example)
    theta = None if context is None else jnp.asarray(context)
    dtype = fit.params["gaussian"][0][0].dtype
    key = jax.random.key(0)
    impl = str(jax.random.key_impl(key))
    dimension = fit.posterior.dimension

    def single(params, rows, physical, eps, raw_key):
        batch = {"inputs": rows, "theta": physical}
        outputs, _ = _predict_draw(
            fit.posterior,
            fit.state._replace(parameters=params),
            fit.model,
            batch,
            eps,
            jax.random.wrap_key_data(raw_key, impl=impl),
        )
        return _portable_outputs(outputs)

    def spec(value):
        return jax.ShapeDtypeStruct(value.shape, value.dtype)

    with jax.default_device(resolve_device("cpu")):
        exported, serialized, _ = export_and_serialize(
            single,
            jax.tree_util.tree_map(spec, fit.params),
            spec(inputs),
            None if theta is None else spec(theta),
            jax.ShapeDtypeStruct((dimension,), dtype),
            spec(jax.random.key_data(key)),
            platforms=platforms,
        )
    return serialized, {
        "format": _FORMAT,
        "inputs": _array_spec(inputs),
        "context": None if theta is None else _array_spec(theta),
        "noise": _array_spec(jax.ShapeDtypeStruct((dimension,), dtype)),
        "key_impl": impl,
        "blocks": [
            {"leaves": list(block.leaves), "full_covariance": block.full_covariance}
            for block in fit.posterior.blocks
        ],
        "deterministic_leaves": list(fit.posterior.deterministic),
        "requires_x64": _uses_x64(
            [
                *jax.tree_util.tree_leaves(fit.state),
                *exported.in_avals,
                *exported.out_avals,
            ]
        ),
    }


def _array_spec(value):
    return {"shape": list(value.shape), "dtype": np.dtype(value.dtype).name}


def _uses_x64(values):
    types = tuple(map(np.dtype, ("float64", "complex128", "int64", "uint64")))
    return any(getattr(value, "dtype", None) in types for value in values)


def _namedtuple(value):
    return isinstance(value, tuple) and hasattr(value, "_asdict")


def _portable_outputs(outputs):
    """Represent named solver diagnostics without importing their Python types."""
    return jax.tree_util.tree_map(
        lambda value: (
            _portable_outputs(value._asdict()) if _namedtuple(value) else value
        ),
        outputs,
        is_leaf=_namedtuple,
    )


def _inside(root, relative):
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError("VI artifact must remain inside its model bundle.")
    return target


@dataclass(frozen=True)
class VariationalPredictor:
    """A portable posterior, with its fitted parameters and training state."""

    state: Any
    _record: dict
    _graph: Any
    _device: Any

    @property
    def params(self):
        """Return Gaussian means, log scales, factors and jointly fitted leaves."""
        return self.state.parameters

    def predict(self, inputs, *, num_samples=100, seed=0, context=None):
        """Draw repeated predictions for the exported input signature."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        record = self._record
        rows = _prepare(jnp.atleast_2d(inputs), record["inputs"], "inputs")
        physical = _prepare(context, record["context"], "context")
        key = jax.random.key(seed, impl=record["key_impl"])
        draw_key, noise_key = jax.random.split(key)
        dimension = record["noise"]["shape"][0]
        noise = jax.random.normal(
            noise_key, (num_samples, dimension), dtype=record["noise"]["dtype"]
        )
        keys = jax.random.split(draw_key, num_samples)
        args = (self.params, rows, physical, noise, jax.random.key_data(keys))
        return {"outputs": self._graph(*jax.device_put(args, self._device))}


def _prepare(value, spec, name):
    if spec is None and value is None:
        return None
    if spec is not None and value is not None:
        array = jnp.asarray(value, dtype=spec["dtype"])
        if list(array.shape) == spec["shape"]:
            return array
    expected = None if spec is None else tuple(spec["shape"])
    raise ValueError(f"Expected exported VI {name} with shape {expected}.")


def load_vi(metadata_path, *, device="cpu"):
    """Restore the posterior checkpoint and executable without the frontend."""
    path = Path(metadata_path).expanduser().resolve()
    record = read_model(path).get("variational", {})
    if record.get("format") != _FORMAT:
        raise ValueError("Model bundle does not contain a supported VI posterior.")
    program = record["program"]
    serialized = _inside(path.parent, program["file"]).read_bytes()
    if hashlib.sha256(serialized).hexdigest() != program["sha256"]:
        raise ValueError("Portable VI program checksum mismatch.")
    if record["requires_x64"]:
        enable_export_precision("float64")
    _, call, _ = deserialize_exported(serialized)
    state, _ = load_checkpoint(_inside(path.parent, record["checkpoint"]))

    @jax.jit
    def draws(params, rows, physical, noise, keys):
        return jax.lax.map(
            lambda pair: call(params, rows, physical, *pair),
            (noise, keys),
        )

    return VariationalPredictor(state, record, draws, resolve_device(device))
