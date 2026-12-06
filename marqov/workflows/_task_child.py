"""Child-process entry point for scrubbed task execution.

This script is invoked by ``execute_task`` as a subprocess.  It runs inside
a minimal, allowlisted environment (no host-provided secrets) and is the
ONLY place ``cloudpickle.loads`` is called on user-supplied bytes.

Protocol (file-based, never stdout):
- Reads:  ``$WORKDIR/func_ref``   — raw bytes, base64-decoded cloudpickle of the fn
          ``$WORKDIR/args.json``  — JSON list of args (may contain __cloudpickle__ blobs)
          ``$WORKDIR/kwargs.json`` — JSON dict of kwargs
- Writes: on success, ``$WORKDIR/result.json``: {"node_id": ..., "result": <serialized>}
          on failure, ``$WORKDIR/error.json``:  {"node_id": ..., "error": <str>}
          (``result.json`` is never written on failure)

Exit codes: 0 = success, 1 = error (error written to error.json).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any


def _deserialize_value(value: Any) -> Any:
    """Deserialize a value from JSON transport (mirrors activity._deserialize_value)."""
    import cloudpickle

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    elif isinstance(value, list):
        return [_deserialize_value(item) for item in value]
    elif isinstance(value, dict):
        if value.get("__cloudpickle__"):
            return cloudpickle.loads(base64.b64decode(value["data"]))
        return {k: _deserialize_value(v) for k, v in value.items()}
    else:
        return value


def _unbox_numpy_scalar(value: Any) -> Any:
    """Unbox NumPy bool/integer/float scalars without narrowing extended precision.

    Mirrored in activity._unbox_numpy_scalar; keep the two in sync.
    """
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, (np.bool_, np.integer, np.floating)):
        scalar = value.item()
        if type(scalar) in (bool, int, float):
            return scalar
    return value


def _serialize_value(value: Any) -> Any:
    """Serialize a value for JSON transport (mirrors activity._serialize_value).

    A dict with any non-str key is pickled whole so it keeps its keys.
    """
    import cloudpickle

    value = _unbox_numpy_scalar(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    elif isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    elif isinstance(value, dict) and all(isinstance(k, str) for k in value):
        if value.get("__cloudpickle__"):
            return value
        return {k: _serialize_value(v) for k, v in value.items()}
    else:
        return {
            "__cloudpickle__": True,
            "data": base64.b64encode(cloudpickle.dumps(value)).decode("utf-8"),
        }


# json.dumps escapes a character to at most 12 bytes, so this stays under the
# parent's 64 KiB MAX_ERROR_BYTES with room for the envelope.
_MAX_ERROR_CHARS = 5000


def main() -> int:
    workdir = Path(os.environ.get("MARQOV_TASK_WORKDIR", ""))
    if not workdir or not workdir.is_dir():
        sys.stderr.write("MARQOV_TASK_WORKDIR not set or not a directory\n")
        return 1

    node_id = (workdir / "node_id").read_text().strip()
    result_path = workdir / "result.json"
    error_path = workdir / "error.json"

    def _write_error(msg: str) -> int:
        # Errors go to error.json (separate channel); result.json is never
        # written on failure so the activity can treat result.json as "success only".
        # The tail of a message holds the traceback's end; the clip keeps a real
        # failure under the parent's error.json size cap.
        error_path.write_text(json.dumps({"node_id": node_id, "error": msg[-_MAX_ERROR_CHARS:]}))
        return 1

    try:
        import cloudpickle

        func_bytes = base64.b64decode((workdir / "func_ref").read_text().strip())
        func = cloudpickle.loads(func_bytes)

        args_raw: list[Any] = json.loads((workdir / "args.json").read_text())
        kwargs_raw: dict[str, Any] = json.loads((workdir / "kwargs.json").read_text())

        args = [_deserialize_value(a) for a in args_raw]
        kwargs = {k: _deserialize_value(v) for k, v in kwargs_raw.items()}

    except Exception as e:  # noqa: BLE001 - reported to the parent through the error file
        return _write_error(f"Deserialization error: {type(e).__name__}: {e}")

    try:
        if asyncio.iscoroutinefunction(func):
            result = asyncio.run(func(*args, **kwargs))
        else:
            result = func(*args, **kwargs)
    except Exception as e:  # noqa: BLE001 - reported to the parent through the error file
        import traceback
        tb = traceback.format_exc()
        return _write_error(f"Task error: {type(e).__name__}: {e}\n{tb}")

    try:
        serialized = _serialize_value(result)
        # Atomic write: temp + rename so the parent never reads a partial file.
        tmp_path = result_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps({"node_id": node_id, "result": serialized}))
        tmp_path.rename(result_path)
    except Exception as e:  # noqa: BLE001 - reported to the parent through the error file
        return _write_error(f"Serialization error: {type(e).__name__}: {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
