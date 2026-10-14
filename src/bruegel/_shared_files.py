from __future__ import annotations

import os
from pathlib import Path

# Annotation state lives in group-shared workspaces, so any group member must be
# able to open, lock, and replace what another one wrote.
SHARED_FILE_MODE = 0o660


def open_shared(path: Path, flags: int) -> int:
    descriptor = os.open(path, flags, SHARED_FILE_MODE)
    if os.fstat(descriptor).st_uid == os.geteuid():
        os.fchmod(descriptor, SHARED_FILE_MODE)
    return descriptor
