"""Common integrity and precision handling for portable JAX programs."""

import hashlib
from pathlib import Path

import jax
import numpy as np

from .serialization import atomic_write


def write_exported_program(serialized, manifest, directory):
    """Write a checksummed portable program beside its bundle metadata."""
    manifest = dict(manifest)
    digest = hashlib.sha256(serialized).hexdigest()
    if digest != manifest["sha256"]:
        raise ValueError("Portable program checksum does not match its manifest.")
    manifest["format"] = "ohagi_jax_program_v1"
    path = Path(directory) / f"model_{digest}.jax_export"
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest["file"] = path.name
    atomic_write(path, serialized)
    return manifest


def enable_export_precision(dtype):
    """Enable JAX x64 when the portable artifact requires it."""
    if np.dtype(dtype) == np.dtype("float64") and not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)
