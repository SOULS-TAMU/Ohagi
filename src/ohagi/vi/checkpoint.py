"""VI checkpoint helpers using the shared pickle-free format."""

from dataclasses import asdict

from ohagi.io.checkpoints import load_checkpoint, save_checkpoint

from .bank import SampleBank


def save(path, state, bank):
    """Persist optimizer, draws identity, state and RNG using OHAGI's format."""
    return save_checkpoint(path, state, metadata={"vi_bank": asdict(bank)})


def load(path):
    """Restore state and bank. The caller recreates the same objective/layout."""
    state, metadata = load_checkpoint(path)
    if "vi_bank" not in metadata:
        raise ValueError("Checkpoint does not contain a VI sample bank.")
    return state, SampleBank(**metadata["vi_bank"])
