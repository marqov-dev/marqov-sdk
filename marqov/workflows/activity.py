"""Temporal activities for task execution.

This module contains all marqov-aware code that runs inside Temporal activities.
Activities are NOT sandboxed like workflows, so they can safely import quantum
libraries (quantumflow, sympy, etc.).

The key architectural principle:
- Workflows = pure coordination (no marqov imports)
- Activities = all computation (imports anything)

The task body (cloudpickle.loads + run) executes in an isolated,
**scrubbed subprocess** — the activity process itself never calls
cloudpickle.loads on func_ref or the result.  The result is forwarded
opaquely (as a JSON blob) so Temporal carries the bytes without this
process deserialising them.
"""

from __future__ import annotations

import asyncio
import base64
import errno
import json
import os
import shutil
import signal
import stat
import sys
from collections import deque
from pathlib import Path
from typing import Any

from temporalio import activity
from temporalio.exceptions import ApplicationError

from marqov.workflows._child_env import (
    build_child_env,
    keep_task_workdir_requested,
    new_task_workdir,
)

# Heartbeat interval for execute_task. Temporal throttles forwarding to 80%
# of heartbeat_timeout (48s for 60s timeout), so the send interval just needs
# to be well under 48s. 10s gives ~4 heartbeats per forward window.
_HEARTBEAT_INTERVAL_S = 10

# Path to the child entry-point (same package, found via __file__).
_CHILD_SCRIPT = str(Path(__file__).parent / "_task_child.py")

# Size caps for child output files.  A child must never return so much data
# that reading it exhausts the worker process.
# error.json is small and structured (our code); 64 KiB is generous.
# Temporal rejects any single payload (one activity argument or result) over
# 2 MB. The limit is fixed on Temporal Cloud and is the default on a self-hosted
# service. The 4 MB gRPC limit applies to a whole request, not to one payload.
# 2 MB is taken as decimal here, which leaves headroom under 2 MiB for the
# payload's metadata.
TEMPORAL_PAYLOAD_LIMIT_BYTES: int = 2_000_000
# result.json is capped at that limit: a larger result would pass a higher cap
# and then be rejected by Temporal itself, a confusing failure. The same cap
# applies to task arguments (see decorators._transport_input).
# Storing larger results outside Temporal and passing a reference is not built yet.
MAX_ERROR_BYTES: int = 64 * 1024         # 64 KiB
MAX_RESULT_BYTES: int = TEMPORAL_PAYLOAD_LIMIT_BYTES

# Appended to every "result too large" error: what the user can do about it.
_OVERSIZE_RESULT_HINT: str = (
    " Return less (for example counts instead of a full statevector), or save "
    "the data to storage your task can reach and return its location."
)

# The child's stderr is drained continuously (see _StderrTail) so that a chatty
# task cannot fill the OS pipe and block forever in write().  Only the last
# MAX_STDERR_TAIL_BYTES are kept: a runaway task must not be able to grow the
# worker's memory, and the tail is the part that explains a crash.
MAX_STDERR_TAIL_BYTES: int = 32 * 1024   # 32 KiB


class _StderrTail:
    """Bounded ring buffer over a child's stderr.

    Keeps at most ``limit`` bytes (the most recent ones) and counts how many
    earlier bytes were discarded, so a truncated tail is never mistaken for
    the child's whole output.
    """

    def __init__(self, limit: int = MAX_STDERR_TAIL_BYTES) -> None:
        self._limit = limit
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self.dropped = 0

    def feed(self, data: bytes) -> None:
        """Append a chunk, evicting the oldest bytes past the limit."""
        self._chunks.append(data)
        self._size += len(data)
        while self._chunks and self._size - len(self._chunks[0]) >= self._limit:
            oldest = self._chunks.popleft()
            self._size -= len(oldest)
            self.dropped += len(oldest)
        if self._size > self._limit:
            excess = self._size - self._limit
            head = self._chunks.popleft()
            self._chunks.appendleft(head[excess:])
            self._size -= excess
            self.dropped += excess

    def text(self) -> str:
        """Decode the retained tail, replacing any bytes split by truncation."""
        return b"".join(self._chunks).decode(errors="replace")


async def _drain_stderr(stream: asyncio.StreamReader, tail: _StderrTail) -> None:
    """Read ``stream`` to EOF, keeping only the last bytes in ``tail``."""
    while True:
        chunk = await stream.read(8192)
        if not chunk:
            return
        tail.feed(chunk)


# Bounds for child-derived text quoted back in failure messages.  The child
# wrote up to MAX_RESULT_BYTES of attacker-chosen content, and an oversized
# failure message would blow Temporal's payload limit: the failure response is
# then rejected and the non-retryable signal is lost.  Every fragment of a
# validation message that came from the child goes through _clip first.
_MAX_QUOTED_CHARS: int = 200
_MAX_QUOTED_KEYS: int = 10
_MAX_QUOTED_KEY_CHARS: int = 40
_MAX_QUOTED_KEY_LIST_CHARS: int = 400


def _clip(text: str, limit: int = _MAX_QUOTED_CHARS) -> str:
    """Return ``text`` truncated to ``limit`` characters, marking truncation."""
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _clip_keys(keys: list[str]) -> str:
    """Render an envelope's keys for a message, bounded in count and length.

    Both the number of keys and each key are bounded, and so is the rendered
    list: the child chooses how many keys it writes and how long each one is.
    """
    shown = [_clip(repr(key), _MAX_QUOTED_KEY_CHARS) for key in keys[:_MAX_QUOTED_KEYS]]
    if len(keys) > _MAX_QUOTED_KEYS:
        shown.append(f"... ({len(keys)} keys total)")
    return "[" + _clip(", ".join(shown), _MAX_QUOTED_KEY_LIST_CHARS) + "]"


def _deserialize_value(value: Any) -> Any:
    """Deserialize a value from JSON transport.

    Handles cloudpickle-encoded complex objects.

    NOTE: This function is called client-side by WorkflowDispatch.run() and
    run_with_ids() (the caller owns the pickled bytes) and by tests.
    execute_task and prepare_node_inputs MUST NOT call it: results are
    forwarded opaquely through the worker.
    """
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

    Mirrored in _task_child._unbox_numpy_scalar; keep the two in sync.
    """
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, (np.bool_, np.integer, np.floating)):
        scalar = value.item()
        if type(scalar) in (bool, int, float):
            return scalar
    return value


def _cloudpickle_envelope(value: Any) -> dict[str, Any]:
    """Wrap a non-JSON-native value in the ``__cloudpickle__`` transport envelope.

    Used for task results (``_serialize_value``; ``_task_child`` keeps its own
    copy of the same shape) and for task arguments (``decorators._transport_arg``),
    so both directions use one envelope shape.
    """
    import cloudpickle

    return {
        "__cloudpickle__": True,
        "data": base64.b64encode(cloudpickle.dumps(value)).decode("utf-8"),
    }


def _serialize_value(value: Any) -> Any:
    """Serialize a value for JSON transport.

    Uses cloudpickle for complex objects, JSON-compatible types pass through.
    NumPy bool/integer/float scalars are unboxed to Python bool/int/float.
    A dict with any non-str key is pickled whole so it keeps its keys (JSON
    would turn them into strings).

    Mirrored in _task_child._serialize_value; keep the two in sync.
    """
    value = _unbox_numpy_scalar(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    elif isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    elif isinstance(value, dict) and all(isinstance(k, str) for k in value):
        # Check for our special marker types
        if value.get("__cloudpickle__"):
            return value
        return {k: _serialize_value(v) for k, v in value.items()}
    else:
        # Complex object - use cloudpickle
        return _cloudpickle_envelope(value)


def _read_child_output(
    path: Path, limit: int, node_id: str, oversize_hint: str = ""
) -> bytes | None:
    """Return the bytes of a child output file, or None if the child wrote none.

    The child owns its workdir, so the path may be anything the task body put
    there. A size check on the path would follow a symlink: /dev/zero reports
    size 0 and then never stops reading, and a FIFO blocks the event loop on
    open. So the file is opened without following links and without blocking,
    must be a regular file, and at most ``limit`` bytes are read from it.
    Windows has neither open flag: there a link is refused before the open (the
    child and its descendants are dead by now, so nothing can swap the file in
    between), and its filesystem holds no FIFOs. ``O_BINARY`` exists only on
    Windows, where a descriptor otherwise translates line endings.
    These failures are the task's own doing, so retrying cannot help.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        elif stat.S_ISLNK(os.lstat(path).st_mode):
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP))
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        reason = "it is a symlink" if exc.errno == errno.ELOOP else _clip(f"{exc}")
        raise ApplicationError(
            f"Task {node_id} left a {path.name} that could not be opened: {reason}.",
            non_retryable=True,
        ) from exc

    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ApplicationError(
            f"Task {node_id} left a {path.name} that is not a regular file.",
            non_retryable=True,
        )
    with os.fdopen(fd, "rb") as output:
        data = output.read(limit + 1)

    if len(data) > limit:
        raise ApplicationError(
            f"Task {node_id} left a {path.name} over the {limit}-byte limit."
            f"{oversize_hint}",
            non_retryable=True,
        )
    return data


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    """Kill the child and everything it started.

    On POSIX this SIGKILLs the child's process group: ``start_new_session=True``
    makes pgid == pid, so grandchildren die with it instead of lingering.
    Windows has no process groups to kill. There only the child is killed, and
    the job object it joined at startup ends its descendants with it (see
    ``_task_child._end_descendants_with_this_process``).
    Safe to call after the child has exited: a group with no members left
    raises ProcessLookupError, and ``proc.kill()`` on a reaped child is a no-op
    or raises ProcessLookupError, both of which are swallowed.
    """
    if hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError):
            pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass


@activity.defn
async def execute_task(
    node_id: str,
    func_ref: str,
    args_json: str,
    kwargs_json: str,
    provider_env: dict[str, str] | None = None,
) -> str:
    """Execute a single task node in a scrubbed subprocess.

    The activity process NEVER calls cloudpickle.loads on func_ref, args, or
    the result — all deserialization happens inside a scrubbed child process.
    The result VALUE is returned **opaquely** as a JSON string containing the
    raw serialized blob produced by the child.  The result ENVELOPE is parsed
    and validated here (shape plus node_id), because the child owns its
    workdir and must not be able to name a different node.

    When the child exits, its whole process group is killed, so a process the
    task body left running does not outlive the task. The task's workdir is
    then removed (in a thread, off the event loop) once the output has been
    read, whether the task succeeded, failed or was cancelled (a Temporal
    timeout arrives as a cancellation, and a further cancellation during the
    removal does not cut it short). Heartbeats continue until the removal has
    finished, so a slow removal cannot trip the heartbeat timeout and retry a
    task that has already completed. Setting ``MARQOV_KEEP_TASK_WORKDIR``
    to ``1``, ``true``, ``yes`` or ``on`` keeps it and logs its path, as a
    debugging aid.

    Args:
        node_id: Unique identifier for this node.
        func_ref: Base64-encoded cloudpickle of the function.
        args_json: JSON-encoded list of arguments.
        kwargs_json: JSON-encoded dict of keyword arguments.
        provider_env: Optional provider credentials to inject into the child env
            (e.g. AWS keys for a Braket task).  Never inherited from the parent
            process env — only what is explicitly passed here enters the child.
            ``JobWorkflow`` never passes it, so a task dispatched through
            ``WorkflowDispatch`` runs with no provider credentials. A host
            runner that invokes this activity itself must supply them.

    Returns:
        JSON-encoded result with node_id and opaque result blob.

    Raises:
        ApplicationError: Non-retryable, if the child wrote a result envelope
            that is not a JSON object with exactly ``node_id`` and ``result``,
            or whose ``node_id`` does not match this activity's ``node_id``;
            or if ``result.json`` or ``error.json`` is a symlink, is not a
            regular file, is over its size cap, or (for ``error.json``) is not
            a JSON object.
    """
    workdir = new_task_workdir(node_id)
    # One heartbeat loop spans the child run AND the workdir removal: a large
    # workdir can take longer to remove than the heartbeat timeout, and a
    # timeout there would retry a task that already finished.
    heartbeat_task = asyncio.create_task(_heartbeat_loop(node_id))
    try:
        try:
            return await _run_task_in_workdir(
                workdir, node_id, func_ref, args_json, kwargs_json, provider_env
            )
        finally:
            if keep_task_workdir_requested():
                activity.logger.info("Keeping workdir for node %s: %s", node_id, workdir)
            else:
                await _remove_task_workdir(workdir)
    finally:
        heartbeat_task.cancel()
        # asyncio.wait does not raise the loop's own outcome, so a cancellation
        # of execute_task itself that lands here still propagates instead of
        # being mistaken for the loop's.
        await asyncio.wait({heartbeat_task})
        if not heartbeat_task.cancelled():
            # Already reported by _heartbeat_loop; retrieve it so it does not
            # mask the activity's own outcome (result, child error, or
            # cancellation) or log as never retrieved.
            heartbeat_task.exception()


async def _heartbeat_loop(node_id: str) -> None:
    """Send heartbeats to Temporal until cancelled."""
    try:
        while True:
            await asyncio.sleep(_HEARTBEAT_INTERVAL_S)
            activity.heartbeat(f"executing {node_id}")
    except asyncio.CancelledError:
        raise
    except Exception:
        # Heartbeating has stopped. Without this log the operator would see
        # only a Temporal heartbeat timeout, never the actual cause.
        activity.logger.exception("Heartbeat loop failed for node %s", node_id)
        raise


async def _remove_task_workdir(workdir: Path) -> None:
    """Remove ``workdir`` off the event loop, finishing even if cancelled meanwhile.

    The removal runs in a thread so a large workdir does not stall the event
    loop, and ``execute_task`` keeps heartbeating until it has finished.
    It is shielded, and a cancellation that arrives while it runs is held
    back until the removal has finished, then re-raised.
    """
    removal = asyncio.ensure_future(
        asyncio.to_thread(shutil.rmtree, workdir, ignore_errors=True)
    )
    cancelled = False
    while not removal.done():
        try:
            await asyncio.shield(removal)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def _run_task_in_workdir(
    workdir: Path,
    node_id: str,
    func_ref: str,
    args_json: str,
    kwargs_json: str,
    provider_env: dict[str, str] | None,
) -> str:
    """Body of ``execute_task``: run the child in ``workdir`` and read its output.

    Heartbeats are sent by ``execute_task``, which keeps them going until the
    workdir has been removed.
    """
    result_path = workdir / "result.json"

    # Write inputs for the child.  func_ref is base64-encoded; write the text
    # so the child can decode it (writing decoded bytes would require the child
    # to know the encoding; keeping b64 is simpler and avoids double-decode).
    (workdir / "node_id").write_text(node_id)
    (workdir / "func_ref").write_text(func_ref)
    (workdir / "args.json").write_text(args_json)
    (workdir / "kwargs.json").write_text(kwargs_json)

    child_env = build_child_env(workdir, provider_env=provider_env)
    # The child needs to know its workdir.
    child_env["MARQOV_TASK_WORKDIR"] = str(workdir)

    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        _CHILD_SCRIPT,
        stdout=asyncio.subprocess.DEVNULL,  # child logs go to stderr; don't mix
        stderr=asyncio.subprocess.PIPE,
        env=child_env,
        start_new_session=True,
    )

    child_task = asyncio.create_task(proc.wait())

    # Drain the child's stderr for the whole of its lifetime.  asyncio's
    # StreamReader stops reading once its buffer hits its limit, so an
    # undrained pipe fills, the child blocks in write() and proc.wait() never
    # returns.  This is the ONLY reader of proc.stderr.
    stderr_tail = _StderrTail()
    stderr_task: asyncio.Task[None] | None = None
    if proc.stderr is not None:
        stderr_task = asyncio.create_task(_drain_stderr(proc.stderr, stderr_tail))

    try:
        await child_task
        # Anything the task body left running in its process group (a
        # grandchild) dies now, before the output is read and the workdir is
        # removed, so it cannot rewrite either afterwards.
        _kill_process_group(proc)
        if stderr_task is not None:
            # The child has exited; let the reader reach EOF so the tail is
            # complete before it is used in an error message.
            try:
                await asyncio.wait_for(stderr_task, timeout=2)
            except TimeoutError:
                pass
    except asyncio.CancelledError:
        # Activity was cancelled by Temporal — kill the child and propagate.
        _kill_process_group(proc)
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except (TimeoutError, asyncio.CancelledError):
            pass
        activity.logger.warning("Activity cancelled for node %s — child killed", node_id)
        raise
    finally:
        if stderr_task is not None:
            stderr_task.cancel()
            try:
                await stderr_task
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001 - logged; the task's own result decides the outcome
                activity.logger.exception("Stderr reader failed for node %s", node_id)

    # --- Separate error channel -------------------------------------------
    # The child writes failures to error.json and successes to result.json.
    # Both are read through _read_child_output: the child owns its workdir, so
    # neither file can be trusted to be small, or even to be a file.
    # The success path validates the result ENVELOPE and forwards the result
    # VALUE opaquely: the activity never calls cloudpickle.loads on it.
    error_bytes = _read_child_output(workdir / "error.json", MAX_ERROR_BYTES, node_id)
    if error_bytes is not None:
        # A real failure is valid JSON from _task_child, clipped under the cap.
        # Anything else was forged by the task, and must not earn a retry.
        try:
            error_data = json.loads(error_bytes.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise ApplicationError(
                f"Task {node_id} left an error.json that could not be parsed as "
                f"JSON: {_clip(f'{type(exc).__name__}: {exc}')}",
                non_retryable=True,
            ) from exc
        if not isinstance(error_data, dict):
            raise ApplicationError(
                f"Task {node_id} left an error.json that is not a JSON object "
                f"(got {type(error_data).__name__}).",
                non_retryable=True,
            )
        raise RuntimeError(
            f"Task {node_id} failed in child process: {error_data.get('error', '(no message)')}"
        )

    result_bytes = _read_child_output(
        result_path,
        MAX_RESULT_BYTES,
        node_id,
        oversize_hint=(
            " That is the most one task may return (Temporal's limit for one "
            "payload)." + _OVERSIZE_RESULT_HINT
        ),
    )
    if result_bytes is not None:
        # The child owns its workdir, so result.json is whatever the child
        # chose to write. Validate the ENVELOPE before returning it: the
        # parent must not forward a node_id the child picked, and must not
        # hand malformed bytes to the workflow, where a json.loads failure
        # would wedge the workflow task (marqov-sdk#141).
        #
        # Parsing the envelope here is bounded: _read_child_output read at
        # most the cap, so json.loads never sees more than that. The
        # security property that matters is unchanged: the activity still
        # never cloudpickle.loads the child's result. The result VALUE stays
        # opaque, it is re-serialised as-is and deserialised only by the next
        # task's child.
        #
        # decode and json.loads are both inside the try: non-UTF-8 bytes
        # raise UnicodeDecodeError and deeply nested input raises
        # RecursionError, and neither is a JSONDecodeError. Uncaught, they
        # would surface as ordinary retryable activity failures rather than
        # the non-retryable failure a malformed envelope deserves.
        # (JSONDecodeError and UnicodeDecodeError are both ValueError.)
        try:
            envelope = json.loads(result_bytes.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise ApplicationError(
                f"Task {node_id} wrote a result.json that could not be parsed as "
                f"JSON: {_clip(f'{type(exc).__name__}: {exc}')}",
                non_retryable=True,
            ) from exc

        if not isinstance(envelope, dict):
            raise ApplicationError(
                f"Task {node_id} wrote a result.json that is not a JSON object "
                f"(got {type(envelope).__name__}).",
                non_retryable=True,
            )

        expected_keys = {"node_id", "result"}
        actual_keys = set(envelope)
        if actual_keys != expected_keys:
            raise ApplicationError(
                f"Task {node_id} wrote a result envelope with keys "
                f"{_clip_keys(sorted(actual_keys))}; expected exactly "
                f"{sorted(expected_keys)}.",
                non_retryable=True,
            )

        claimed_node_id = envelope["node_id"]
        if claimed_node_id != node_id:
            raise ApplicationError(
                f"Task {node_id} wrote a result envelope claiming node_id "
                f"{_clip(repr(claimed_node_id))}; expected {node_id!r}. Refusing to "
                f"forward a result that could overwrite another node's value.",
                non_retryable=True,
            )

        # Re-serialise from the parsed object with the activity's own node_id,
        # so the returned bytes are the activity's envelope, not the child's.
        returned = json.dumps({"node_id": node_id, "result": envelope["result"]})
        # Temporal encodes this string as JSON again, so quotes, backslashes
        # and non-ASCII characters in it grow. Measure what Temporal receives:
        # a result under the file cap can still be over its payload limit.
        payload_bytes = len(json.dumps(returned).encode("utf-8"))
        if payload_bytes > TEMPORAL_PAYLOAD_LIMIT_BYTES:
            raise ApplicationError(
                f"Task {node_id} returned a result that is {payload_bytes} bytes as a "
                f"Temporal payload, over Temporal's {TEMPORAL_PAYLOAD_LIMIT_BYTES}-byte "
                "limit for one payload (encoding makes quotes, backslashes and "
                "non-ASCII characters larger)." + _OVERSIZE_RESULT_HINT,
                non_retryable=True,
            )
        return returned

    # No result file — child crashed before writing anything.
    rc = proc.returncode
    stderr_snippet = stderr_tail.text()
    dropped_note = (
        f" (last {MAX_STDERR_TAIL_BYTES} bytes; {stderr_tail.dropped} earlier bytes dropped)"
        if stderr_tail.dropped
        else ""
    )
    raise RuntimeError(
        f"Task {node_id} child exited with code {rc} and no result.\n"
        f"Stderr{dropped_note}: {stderr_snippet}"
    )


@activity.defn
async def prepare_node_inputs(
    node_data_json: str,
    completed_results_json: str,
) -> str:
    """Prepare inputs for a node by resolving dependencies.

    This activity resolves proxy references in arguments by looking up
    results from previously completed nodes.

    Upstream results are kept **opaque** — they are passed through as-is
    (still in their __cloudpickle__ envelope) without deserialization.
    The child process for the next execute_task call will deserialize them.

    Args:
        node_data_json: JSON with node's args, kwargs, and dependency info.
        completed_results_json: JSON dict of node_id -> result for completed nodes.

    Returns:
        JSON with resolved args and kwargs ready for execution.
    """
    node_data = json.loads(node_data_json)
    completed = json.loads(completed_results_json)

    def resolve_arg(arg: Any) -> Any:
        """Recursively resolve proxy references."""
        if isinstance(arg, dict) and arg.get("__proxy__"):
            node_id = arg["node_id"]
            if node_id not in completed:
                raise ValueError(f"Dependency {node_id} not yet computed")
            # Pass the upstream result through opaquely — do NOT deserialize.
            return completed[node_id]
        elif isinstance(arg, list):
            return [resolve_arg(item) for item in arg]
        elif isinstance(arg, dict):
            return {k: resolve_arg(v) for k, v in arg.items()}
        return arg

    resolved_args = [resolve_arg(arg) for arg in node_data["args"]]
    resolved_kwargs = {k: resolve_arg(v) for k, v in node_data["kwargs"].items()}

    return json.dumps({
        "node_id": node_data["node_id"],
        "func_ref": node_data["func_ref"],
        "args": resolved_args,
        "kwargs": resolved_kwargs,
    })
