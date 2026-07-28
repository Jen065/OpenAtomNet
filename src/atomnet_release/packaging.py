"""Safe materialisation helpers."""

from __future__ import annotations

import shutil
from pathlib import Path


def copy_file(source: Path, destination: Path, *, dry_run: bool = True, force: bool = False) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {destination}; pass --force")
    if dry_run:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
