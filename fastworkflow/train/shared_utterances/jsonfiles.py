"""JSON in a model's answer, and the JSON cache files of the stages that ask a model. Standard library only.

- ``first_json``: the first complete JSON array (or object) in a text, whatever comes before or after it.
- ``read_json_file``: a cache file's content, or a ``CacheFileError`` that names the file when it is not JSON.
- ``merge_write``: one record into a cache file: the file is read again right before it is replaced (so a record another
  worker wrote meanwhile is kept), written to a temp file in the same directory and moved into place (``os.replace``), so
  a reader never sees half a file. Writers in one process are serialised by a lock per file; two processes can still
  lose each other's last record (no file lock), as before.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Optional

_DECODER = json.JSONDecoder()


def first_json(text: Optional[str], kind: type = list, accept: Optional[Callable[[Any], bool]] = None) -> Optional[Any]:
    """The first complete JSON value of type *kind* (``list`` or ``dict``) in *text*, decoded from each ``[`` (or ``{``)
    in turn, that *accept* (when given) accepts; None when there is none. Text after the value (a note, a second array)
    is ignored."""
    text = text or ""
    opener = "[" if kind is list else "{"
    at = text.find(opener)
    while at != -1:
        try:
            found, _end = _DECODER.raw_decode(text, at)
        except json.JSONDecodeError:
            found = None
        if isinstance(found, kind) and (accept is None or accept(found)):
            return found
        at = text.find(opener, at + 1)
    return None


class CacheFileError(ValueError):
    """A cache file that is not valid JSON."""


def read_json_file(path: Path) -> dict:
    """The JSON object in the cache file at *path* ({} when there is no file)."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        found = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise CacheFileError(f"cache file {path} is not valid JSON ({exc.msg} at line {exc.lineno}, column {exc.colno}); "
                             f"move it aside or delete it to start that cache over") from None
    if not isinstance(found, dict):
        raise CacheFileError(f"cache file {path} holds a {type(found).__name__}, not a JSON object")
    return found


_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(str(Path(path).resolve()), threading.Lock())


def write_atomic(path: Path, data: dict) -> None:
    """*data* as the whole content of *path*, through a temp file in the same directory and ``os.replace``."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(data, indent=1, sort_keys=True))
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def merge_write(path: Path, key: str, record: Any) -> None:
    """Put *record* under *key* in the cache file at *path*, keeping every other record the file holds right now."""
    with _lock_for(path):
        data = read_json_file(path)
        data[key] = record
        write_atomic(path, data)
