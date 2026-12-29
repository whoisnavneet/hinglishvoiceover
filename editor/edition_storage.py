"""Canonical daily archive vs necessary, short-lived production inputs.

The staging directory is not a deliverable. Keep only required retry/recovery
evidence there until publication succeeds; the publisher clears its exact dated
staging directory after the troubleshooting window. Legacy checkpoints remain
readable to avoid resetting audio retries or accidentally regenerating audio.
"""
import datetime as dt
from pathlib import Path
import shutil

CANONICAL_FILES = ("script.txt", "sources.txt", "audio.wav")

def edition_paths(day, root=Path(".")):
    if dt.date.fromisoformat(day).isoformat() != day:
        raise ValueError("Invalid edition")
    root = Path(root)
    archive = root / "news" / day
    staging = root / "production-state" / day
    # Legacy active checkpoint support; new editions use production-state.
    work = archive if not staging.exists() and (archive / "narration.json").is_file() else staging
    return archive, work

def archive_ready(archive):
    return all((archive / name).is_file() and (archive / name).stat().st_size > 0 for name in CANONICAL_FILES)

def write_canonical(archive, production):
    """Copy exact verified final handoff files, without changing accepted bytes."""
    for name in CANONICAL_FILES:
        if not (production / name).is_file() or (production / name).stat().st_size == 0:
            raise ValueError(f"Missing verified canonical output: {name}")
    archive.mkdir(parents=True, exist_ok=True)
    for name in CANONICAL_FILES:
        target = archive / name
        temp = archive / (name + ".tmp")
        shutil.copy2(production / name, temp)
        temp.replace(target)
