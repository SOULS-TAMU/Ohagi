"""One shared JAX model-bundle format for all frontend task adapters."""

from .bundle import FORMAT, save_model, read_model, load_parameters


def save_vi(
    metadata_path,
    fit,
    *,
    example_input,
    context=None,
    framework=None,
    platforms=("cpu",),
):
    """Save a fitted variational posterior in the shared model bundle."""
    from .variational import save_vi as save

    return save(
        metadata_path,
        fit,
        example_input=example_input,
        context=context,
        framework=framework,
        platforms=platforms,
    )


def load_vi(metadata_path, *, device="cpu"):
    """Load a portable posterior from shared model metadata."""
    from .variational import load_vi as load

    return load(metadata_path, device=device)


__all__ = [
    "FORMAT",
    "save_model",
    "read_model",
    "load_parameters",
    "save_vi",
    "load_vi",
]
