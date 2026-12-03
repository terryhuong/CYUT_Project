"""Shared paths for flat and A/B/C-classified sign samples; no training imports."""
from pathlib import Path


def sample_files(folder):
    """Keep filename order when samples move into classification folders."""
    folder = Path(folder)
    return sorted(folder.rglob('*.npy'),
                  key=lambda p: (p.name, p.relative_to(folder).as_posix()))
