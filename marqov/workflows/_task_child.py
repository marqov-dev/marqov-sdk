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


def _end_descendants_with_this_process() -> None:
    """On Windows, make every process the task starts end when this one does.

    The parent kills a POSIX child's whole process group; Windows has no
    equivalent. Instead this process joins a job object marked kill-on-close.
    Processes it starts join the same job, and Windows kills them when the last
    handle to the job closes, which is when this process ends, however it ends.
    The handle is therefore never closed here. Joining before any task code
    runs, rather than being assigned by the parent, leaves no gap in which a
    process could start outside the job.

    A failure is reported on stderr and the task still runs: only the clean-up
    of processes it leaves behind is lost.
    """
    if sys.platform != "win32":
        return

    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    extended_limit_information = 9  # JobObjectExtendedLimitInformation
    kill_on_job_close = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = kill_on_job_close
    job = kernel32.CreateJobObjectW(None, None)
    if not (
        job
        and kernel32.SetInformationJobObject(
            job, extended_limit_information, ctypes.byref(limits), ctypes.sizeof(limits)
        )
        and kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
    ):
        error = ctypes.WinError(ctypes.get_last_error())
        sys.stderr.write(f"Processes this task leaves running will not be killed: {error}\n")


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
    # Not in main(): importing or calling this module must not put the caller's
    # process in the job.
    _end_descendants_with_this_process()
    sys.exit(main())
