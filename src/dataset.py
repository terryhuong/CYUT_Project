"""Shared paths for flat and A/B/C-classified sign samples; no training imports."""
from pathlib import Path
import re


def recording_group(label, path, data_dir='dynamic_dataset'):
    """Read a recording group independently of the display sample number.

    legacy_blockNNNN_INDEX preserves the original ten-sample block when numeric
    files are renumbered. Timestamp prefixes keep their existing interpretation.
    """
    path = Path(path)
    session = re.match(r'^(\d{8}_\d{6})_', path.stem)
    if session:
        return f'{label}#{session[1]}'
    legacy = re.fullmatch(r'legacy_block(\d+)_\d+', path.stem)
    if legacy:
        return f'{label}#legacy{int(legacy[1])}'
    if path.stem.isdigit():
        return f'{label}#legacy{int(path.stem) // 10}'
    return f'legacy#{Path(data_dir) / label / path.name}'


def sample_files(folder):
    """Keep filename order when samples move into classification folders."""
    folder = Path(folder)
    return sorted(folder.rglob('*.npy'),
                  key=lambda p: (p.name, p.relative_to(folder).as_posix()))
