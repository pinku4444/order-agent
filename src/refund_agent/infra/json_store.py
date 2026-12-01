"""Process-safe JSON file store: a file lock around every read-modify-write, and atomic writes
(temp file + ``os.replace``) so a crash never leaves a half-written file."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from filelock import FileLock

T = TypeVar("T")


class JsonStore:
    def __init__(self, path: Path, default: Any) -> None:
        self.path = path
        self._default = default
        self._lock = FileLock(str(path) + ".lock", timeout=10)
        path.parent.mkdir(parents=True, exist_ok=True)

    def read(self) -> Any:
        with self._lock:
            return self._read_unlocked()

    def update(self, fn: Callable[[Any], T]) -> T:
        """Run ``fn(data)`` under the lock; ``fn`` mutates ``data`` in place and returns a result."""
        with self._lock:
            data = self._read_unlocked()
            result = fn(data)
            self._write_unlocked(data)
            return result

    def write(self, data: Any) -> None:
        with self._lock:
            self._write_unlocked(data)

    def _read_unlocked(self) -> Any:
        if not self.path.exists():
            return json.loads(json.dumps(self._default))
        with self.path.open(encoding="utf-8") as f:
            return json.load(f)

    def _write_unlocked(self, data: Any) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
