"""Compact checkpoints and provenance for paired attention runs."""
import hashlib
import os
import torch

BACKBONE_PREFIX = "encoder.backbone."


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def task_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if not key.startswith(BACKBONE_PREFIX)}


def load_task_state(model, state):
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not key.startswith(BACKBONE_PREFIX) for key in missing):
        raise RuntimeError(f"Invalid compact checkpoint: missing={missing}, unexpected={unexpected}")


def atomic_save(value, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)
