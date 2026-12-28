import contextlib
import io
import json
import os
import os.path as osp
import tempfile
from typing import Any


@contextlib.contextmanager
def io_open(name, mode):
    assert mode in ["r", "w"]
    encoding = "utf-8"
    with io.open(name, mode, encoding=encoding) as f:
        yield f


def atomic_write_json(path: str, data: Any, indent: int | None = 2) -> None:
    """Write JSON data to ``path`` atomically.

    The payload is written to a temporary file in the same directory, flushed
    and synced to disk, then moved into place with :func:`os.replace`. A
    failed or interrupted write therefore never truncates an existing file.

    Args:
        path (str): Destination JSON file path.
        data (Any): JSON-serializable data to write.
        indent (int | None, optional): Indentation passed to
            :func:`json.dump`. Defaults to 2.

    Raises:
        OSError: If writing or replacing the file fails.
        TypeError: If ``data`` is not JSON serializable.
    """
    directory = osp.dirname(osp.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary_file = tempfile.mkstemp(
        prefix=".xal_",
        suffix=".tmp",
        dir=directory,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_file, path)
    finally:
        if osp.exists(temporary_file):
            try:
                os.remove(temporary_file)
            except OSError:
                pass
