"""Writing files that are never left half-written, so an interrupted run can always resume.

The runs decide what to skip by which files exist. A file written in place and interrupted would exist but be
truncated. Here every file is written to a temporary name and renamed into place only once complete: the rename is
atomic, so the file is either the old one, absent, or complete.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import time

RENAME_ATTEMPTS = 20   # OneDrive and virus scanners briefly lock new files on Windows


def _replace(source, target):
    for attempt in range(RENAME_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == RENAME_ATTEMPTS - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


@contextmanager
def atomic_path(path):
    """A temporary path next to `path` to write to; it becomes `path` when the block finishes without error.

    The temporary name keeps the suffix, so np.save does not append another `.npy`.
    """
    path = Path(path)
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    try:
        yield partial
        _replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
