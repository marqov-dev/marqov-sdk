"""Task and workflow decorators for quantum workflow definition.

These decorators provide a simple API for defining quantum-classical
workflows with automatic parallelization.

Example:
    >>> from marqov import task, workflow
    >>>
    >>> @task
    ... def measure(circuit, pauli):
    ...     return executor.run(circuit, pauli)
    >>>
    >>> @workflow
    ... def vqe_step(theta):
    ...     circuit = build(theta)
    ...     z0 = measure(circuit, "ZI")  # Runs in parallel
    ...     z1 = measure(circuit, "IZ")  # Runs in parallel
    ...     return compute(z0, z1)
    >>>
    >>> dispatch = vqe_step(0.5)
    >>> result = await dispatch.run(client)
"""

from __future__ import annotations

import base64
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Any, TypeVar, overload

import cloudpickle

if TYPE_CHECKING:
    from marqov.workflows.capture import WorkflowCapture

from marqov.workflows.graph import (
    TEMPORAL_ARGUMENT_ENCODER,
    ArgumentSnapshot,
    TaskCall,
    TaskConfig,
    TaskNode,
    TaskProxy,
    TransportGraph,
    extract_dependencies,
    generate_node_id,
    get_active_graph,
    set_active_graph,
)

T = TypeVar("T")
F = TypeVar("F", bound=Callable[..., Any])
_NO_CAPTURE_RESULT = object()


def _serialize_arg(arg: Any) -> Any:
    """Serialize an argument for the transport graph.

    Converts TaskProxy objects to placeholder dicts inside lists, tuples
    (namedtuples keep their type) and dict values. Other objects are kept
    as-is in the graph; ``_transport_arg`` encodes them for Temporal.
    """
    if isinstance(arg, TaskProxy):
        return {"__proxy__": True, "node_id": arg.node_id}
    elif isinstance(arg, list):
        return [_serialize_arg(item) for item in arg]
    elif isinstance(arg, tuple):
        items = [_serialize_arg(item) for item in arg]
        if type(arg) is not tuple and hasattr(type(arg), "_make"):
            return type(arg)._make(items)
        return tuple(items)
    elif isinstance(arg, dict):
        return {k: _serialize_arg(v) for k, v in arg.items()}
    else:
        return arg


def _is_marker(value: Any) -> bool:
    """Return True for a ``__proxy__`` placeholder or a ``__cloudpickle__`` envelope."""
    return isinstance(value, dict) and bool(value.get("__proxy__") or value.get("__cloudpickle__"))


def _contains_placeholder(value: Any) -> bool:
    """Return True if a ``__proxy__`` placeholder sits anywhere inside ``value``."""
    if isinstance(value, dict):
        return bool(value.get("__proxy__")) or any(
            _contains_placeholder(item) for item in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_placeholder(item) for item in value)
    return False


def _hides_task_proxy(value: Any) -> bool:
    """Return True if a TaskProxy is reachable inside a value about to be pickled.

    Walks lists, tuples, sets, frozensets and dict keys and values, plus the
    attributes (``vars()``) of objects one level deep. Graph building does not
    record a proxy in those places as a dependency, so pickling it would hand
    the task a TaskProxy instead of the upstream result.
    """
    seen: set[int] = set()

    def visit(item: Any, look_inside_objects: bool) -> bool:
        if isinstance(item, TaskProxy):
            return True
        if isinstance(item, (list, tuple, set, frozenset, dict)):
            if id(item) in seen:
                return False
            seen.add(id(item))
            items = [*item.keys(), *item.values()] if isinstance(item, dict) else item
            return any(visit(i, look_inside_objects) for i in items)
        if look_inside_objects:
            try:
                attributes = vars(item)
            except TypeError:
                return False
            return any(visit(i, False) for i in list(attributes.values()))
        return False

    return visit(value, True)


def _transport_arg(value: Any) -> Any:
    """Encode a graph argument as JSON data for the Temporal workflow input.

    The same envelope as task results (``activity._serialize_value``): JSON values
    pass through, NumPy bool/integer/float scalars are unboxed, lists and
    tuples become lists, and any other object travels in the
    ``__cloudpickle__`` envelope, which only the task child decodes. A
    ``__proxy__`` placeholder or an existing envelope passes through unchanged
    and is never pickled, because ``prepare_node_inputs`` resolves placeholders
    by that marker. A namedtuple (or other tuple subclass) is pickled whole, so
    it arrives as the same type, unless it holds a placeholder, in which case
    it arrives as a list like a plain tuple. A dict with any non-str key is
    pickled whole too, so it arrives with its original keys rather than the
    strings JSON would turn them into; such a dict may not hold a placeholder.

    Raises:
        TypeError: If a value cannot be cloudpickled, if a TaskProxy is
            reachable inside a value that would be pickled (a set, a
            frozenset, an object attribute), or if a dict with a non-str key
            holds a placeholder.
    """
    from marqov.workflows.activity import _cloudpickle_envelope, _unbox_numpy_scalar

    value = _unbox_numpy_scalar(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    elif isinstance(value, list) or (
        isinstance(value, tuple) and (type(value) is tuple or _contains_placeholder(value))
    ):
        return [_transport_arg(item) for item in value]
    elif isinstance(value, dict):
        if _is_marker(value):
            return value
        if all(isinstance(k, str) for k in value):
            return {k: _transport_arg(v) for k, v in value.items()}
        if _contains_placeholder(value):
            raise TypeError(
                "a task result is a value in a dict with non-str keys; such a dict "
                "is pickled whole to keep its keys, so the result could not be "
                "resolved; use str keys or pass the result separately"
            )
    if _hides_task_proxy(value):
        raise TypeError(
            f"a task result is nested inside a {type(value).__qualname__}, where it "
            f"is not resolved before the task runs; pass it directly or inside a "
            f"list, tuple or dict value"
        )
    try:
        return _cloudpickle_envelope(value)
    except Exception as exc:
        raise TypeError(
            f"value of type {type(value).__module__}.{type(value).__qualname__} cannot "
            f"be serialized with cloudpickle: {type(exc).__name__}: {exc}"
        ) from exc


def _encoded_size(encoded: Any) -> int:
    """Return the JSON byte size of an encoded argument.

    ``__cloudpickle__`` payloads are base64 (ASCII, never escaped), so they are
    counted by length rather than dumped a second time.
    """
    import json

    payload_bytes = 0

    def strip(item: Any) -> Any:
        nonlocal payload_bytes
        if isinstance(item, list):
            return [strip(i) for i in item]
        if isinstance(item, dict):
            data = item.get("data")
            is_envelope = set(item) == {"__cloudpickle__", "data"} and item["__cloudpickle__"] is True
            if is_envelope and isinstance(data, str):
                payload_bytes += len(data)
                return {"__cloudpickle__": True, "data": ""}
            return {k: strip(i) for k, i in item.items()}
        return item

    return len(json.dumps(strip(encoded)).encode("utf-8")) + payload_bytes


def _transport_input(func_name: str, label: str, value: Any) -> tuple[Any, int]:
    """Encode one argument, naming the task and argument on failure.

    The encoded argument's JSON is capped at ``activity.MAX_RESULT_BYTES``, the
    same limit the result side applies to a task's ``result.json``.

    Returns:
        The encoded argument and its JSON size in bytes.
    """
    from marqov.workflows.activity import MAX_RESULT_BYTES

    try:
        encoded = _transport_arg(value)
        size = _encoded_size(encoded)
    except TypeError as exc:
        raise TypeError(
            f"Task {func_name!r}: {label} cannot be sent to the task: {exc}"
        ) from exc
    if size > MAX_RESULT_BYTES:
        raise ValueError(
            f"Task {func_name!r}: {label} encodes to {size} bytes, over the "
            f"{MAX_RESULT_BYTES}-byte limit (the task result limit, which is "
            f"Temporal's 2 MB limit for one payload). Pass less, or save the data "
            f"to storage your task can reach and pass its location."
        )
    return encoded, size


def _transport_inputs(
    func_name: str, args: list[Any], kwargs: dict[str, Any]
) -> tuple[list[Any], dict[str, Any]]:
    """Encode one node's arguments, naming the task and argument on failure.

    Each argument, and the node's args and kwargs together, are capped at
    ``activity.MAX_RESULT_BYTES``.
    """
    import json

    from marqov.workflows.activity import MAX_RESULT_BYTES

    encoded_args: list[Any] = []
    # Byte counts follow json.dumps' default separators: "[", "]", "{", "}"
    # and ", " between items, ": " after each key.
    total = 2 + 2 + 2 * max(len(args) - 1, 0) + 2 * max(len(kwargs) - 1, 0)
    for position, arg in enumerate(args):
        encoded, size = _transport_input(func_name, f"positional argument {position}", arg)
        encoded_args.append(encoded)
        total += size
    encoded_kwargs: dict[str, Any] = {}
    for key, value in kwargs.items():
        encoded, size = _transport_input(func_name, f"keyword argument {key!r}", value)
        encoded_kwargs[key] = encoded
        total += len(json.dumps(key).encode("utf-8")) + 2 + size
    if total > MAX_RESULT_BYTES:
        raise ValueError(
            f"Task {func_name!r}: its arguments together encode to {total} bytes, "
            f"over the {MAX_RESULT_BYTES}-byte limit (the task result limit, which is "
            f"Temporal's 2 MB limit for one payload). Pass less, or save the data "
            f"to storage your task can reach and pass its location."
        )
    return encoded_args, encoded_kwargs


ArgumentEncoder = Callable[[TaskCall], Any]

# None: the built-in Temporal encoder. (None, None): capture switched off.
_CaptureSetting = tuple[str | None, ArgumentEncoder | None] | None
_argument_capture: ContextVar[_CaptureSetting] = ContextVar("marqov_argument_capture", default=None)
# The setting in force when each workflow was entered. Every task call in that
# workflow uses it, whatever the body does to the context afterwards.
_graph_capture: weakref.WeakKeyDictionary[TransportGraph, _CaptureSetting] = (
    weakref.WeakKeyDictionary()
)


@contextmanager
def argument_capture(encoder: ArgumentEncoder | None, *, name: str | None = None) -> Iterator[None]:
    """Choose how task arguments are captured for workflows built inside the block.

    A task call inside a ``@workflow`` records its arguments when it is made,
    so a later change to an argument object does not reach the task. By
    default the SDK encodes them for its own Temporal dispatch. A consumer
    that executes a captured workflow another way enters this block BEFORE
    calling the workflow function and supplies its own encoder. The encoder in
    force when a workflow function is entered is used for every task call in
    that workflow, exactly once per call, at the call; entering or leaving a
    block inside the body does not change it. A workflow called inside the body
    takes the encoder in force at its own entry::

        with argument_capture(my_encoder, name="my-runner/1"):
            dispatch = my_workflow(...)
        for node in dispatch.capture().graph.nodes.values():
            node.snapshot  # ArgumentSnapshot(encoder="my-runner/1", ...)

    Args:
        encoder: Called with a ``TaskCall`` for each task call; what it returns
            is stored as ``node.snapshot.value`` and never decoded by the SDK.
            An ``Exception`` it raises is recorded as a failed snapshot (type
            name and message only) and not raised into the workflow function.
            Pass None to switch capture off: nodes get an ``"absent"``
            snapshot and ``node.args`` is all a consumer has.
        name: Identifies the encoder and its format; required with an encoder.

    A workflow built under a custom encoder, or with capture switched off,
    cannot be dispatched to Temporal: that would mean reading arguments after
    the workflow function has returned.
    """
    if encoder is None:
        setting: tuple[str | None, ArgumentEncoder | None] = (None, None)
    else:
        if not isinstance(name, str) or not name or name == TEMPORAL_ARGUMENT_ENCODER:
            raise ValueError("argument_capture needs a name of its own for the encoder")
        setting = (name, encoder)
    token = _argument_capture.set(setting)
    try:
        yield
    finally:
        _argument_capture.reset(token)


def _own_encoding(encoded: Any, payloads: dict[str, str]) -> Any:
    """Copy an encoded argument's containers, sharing equal payload strings.

    The encoding holds only JSON values, so this never touches a caller's
    object. ``payloads`` maps each long string to the first equal one seen, so
    the same array passed to many tasks is held once.
    """
    if isinstance(encoded, list):
        return [_own_encoding(item, payloads) for item in encoded]
    if isinstance(encoded, dict):
        return {key: _own_encoding(value, payloads) for key, value in encoded.items()}
    # Exact str only: a subclass may define its own equality and hashing.
    if type(encoded) is str and len(encoded) > 256:
        return payloads.setdefault(encoded, encoded)
    return encoded


def _temporal_snapshot(payloads: dict[str, str], call: TaskCall) -> ArgumentSnapshot:
    """Encode one task call for the Temporal workflow input, at the call.

    Uses ``_transport_arg``, as dispatch does for a node built by hand. Nothing
    is decoded and no size limit is applied; dispatch checks sizes. On a
    failure the arguments encoded before it are kept, so dispatch can apply
    its checks in the same order as before.
    """
    encoded_args: list[Any] = []
    encoded_kwargs: dict[str, Any] = {}
    try:
        for position, arg in enumerate(call.args):
            encoded = _encode_input(call.func_name, f"positional argument {position}", arg)
            encoded_args.append(_own_encoding(encoded, payloads))
        for key, value in call.kwargs.items():
            encoded = _encode_input(call.func_name, f"keyword argument {key!r}", value)
            encoded_kwargs[key] = _own_encoding(encoded, payloads)
    except Exception as exc:  # noqa: BLE001 - recorded, raised again at dispatch
        return ArgumentSnapshot.failure(
            TEMPORAL_ARGUMENT_ENCODER, exc, call.dependencies, (encoded_args, encoded_kwargs)
        )
    return ArgumentSnapshot(
        encoder=TEMPORAL_ARGUMENT_ENCODER,
        status="ok",
        value=(encoded_args, encoded_kwargs),
        dependencies=call.dependencies,
    )


def _snapshot_call(graph: TransportGraph, call: TaskCall) -> ArgumentSnapshot:
    """Run the one argument encoder in force for this task call.

    The encoder is the one in force when the call's workflow was entered. It
    runs with no workflow active, as encoding at dispatch did: a task called
    from a reducer or from the encoder runs directly and adds no node.
    """
    if graph in _graph_capture:
        setting = _graph_capture[graph]
    else:
        setting = _argument_capture.get()
    set_active_graph(None)
    try:
        if setting is None:
            return _temporal_snapshot(graph.payloads, call)
        name, encoder = setting
        if encoder is None or name is None:
            return ArgumentSnapshot(encoder=None, status="absent", dependencies=call.dependencies)
        try:
            value = encoder(call)
        except Exception as exc:  # noqa: BLE001 - recorded for the consumer, not raised
            return ArgumentSnapshot.failure(name, exc, call.dependencies)
        return ArgumentSnapshot(
            encoder=name, status="ok", value=value, dependencies=call.dependencies
        )
    finally:
        set_active_graph(graph)


def _encode_input(func_name: str, label: str, value: Any) -> Any:
    """Encode one argument with ``_transport_arg``, naming the task and argument on failure."""
    try:
        return _transport_arg(value)
    except TypeError as exc:
        raise TypeError(
            f"Task {func_name!r}: {label} cannot be sent to the task: {exc}"
        ) from exc


def _recorded_inputs(node: TaskNode, snapshot: ArgumentSnapshot) -> tuple[list[Any], dict[str, Any]]:
    """Return a task call's recorded Temporal encoding, checked as dispatch checks it.

    Sizes are checked here, at dispatch, against the limit in force now. The
    order matches ``_transport_inputs``: each argument's size in turn, then a
    recorded encoding failure, then the total.

    Raises:
        RuntimeError: If the call was recorded by another encoder or with
            capture switched off, or its dependencies changed after the call.
        TypeError, ValueError: As ``_transport_inputs`` raises them.
    """
    import json

    from marqov.workflows.activity import MAX_RESULT_BYTES

    name = node.func_name
    if snapshot.encoder != TEMPORAL_ARGUMENT_ENCODER:
        how = (
            "with argument capture switched off"
            if snapshot.encoder is None
            else f"by the argument encoder {snapshot.encoder!r}"
        )
        raise RuntimeError(
            f"Task {name!r} was recorded {how}, so its arguments were not captured "
            f"for Temporal when it was called. Build the workflow outside "
            f"argument_capture() to dispatch it to Temporal."
        )
    if list(node.dependencies) != list(snapshot.dependencies):
        raise RuntimeError(
            f"Task {name!r}: its dependencies were changed after the task was called."
        )

    encoded_args, encoded_kwargs = snapshot.value

    def checked(label: str, encoded: Any) -> int:
        try:
            size = _encoded_size(encoded)
        except TypeError as exc:
            raise TypeError(f"Task {name!r}: {label} cannot be sent to the task: {exc}") from exc
        if size > MAX_RESULT_BYTES:
            raise ValueError(
                f"Task {name!r}: {label} encodes to {size} bytes, over the "
                f"{MAX_RESULT_BYTES}-byte limit (the task result limit, which is "
                f"Temporal's 2 MB limit for one payload). Pass less, or save the data "
                f"to storage your task can reach and pass its location."
            )
        return size

    # Byte counts follow json.dumps' default separators, as in _transport_inputs.
    total = 2 + 2 + 2 * max(len(encoded_args) - 1, 0) + 2 * max(len(encoded_kwargs) - 1, 0)
    for position, encoded in enumerate(encoded_args):
        total += checked(f"positional argument {position}", encoded)
    for key, encoded in encoded_kwargs.items():
        size = checked(f"keyword argument {key!r}", encoded)
        total += len(json.dumps(key).encode("utf-8")) + 2 + size
    if snapshot.status != "ok":
        raise snapshot.error()
    if total > MAX_RESULT_BYTES:
        raise ValueError(
            f"Task {name!r}: its arguments together encode to {total} bytes, "
            f"over the {MAX_RESULT_BYTES}-byte limit (the task result limit, which is "
            f"Temporal's 2 MB limit for one payload). Pass less, or save the data "
            f"to storage your task can reach and pass its location."
        )
    # Copies of the containers: a caller cannot change the record through them.
    return _own_encoding(encoded_args, {}), _own_encoding(encoded_kwargs, {})


@overload
def task[F: Callable[..., Any]](func: F) -> F: ...


@overload
def task(
    *,
    name: str | None = None,
    executor: str = "local",
    retries: int = 0,
    timeout: float = 300.0,
) -> Callable[[F], F]: ...


def task[F: Callable[..., Any]](
    func: F | None = None,
    *,
    name: str | None = None,
    executor: str = "local",
    retries: int = 0,
    timeout: float = 300.0,
) -> F | Callable[[F], F]:
    """Decorator to mark a function as a task.

    Tasks are the basic units of work in a Marqov workflow. When called
    inside a @workflow function, they don't execute immediately - instead they
    return a proxy that registers the call in the transport graph.

    When called outside a workflow, the wrapper just calls the decorated
    function directly (`fn(*args, **kwargs)`); it does not special-case
    coroutine functions. For a sync function that means "executes normally
    and returns its result." For an `async def` function it does NOT await
    it: the call returns a coroutine, and nothing runs until you await it.
    A coroutine that is never awaited is dropped silently, apart from a
    ``RuntimeWarning: coroutine ... was never awaited`` when it is garbage
    collected::

        result = measure(circuit)        # wrong: nothing runs
        result = await measure(circuit)  # right, inside async code
        result = asyncio.run(measure(circuit))  # right, from sync code

    The workflow being built is tracked per context, and a plain
    ``threading.Thread`` starts with an empty one unless Python is set to let
    threads inherit the context (``-X thread_inherit_context``, the default on
    free-threaded builds from 3.14). Without that, a task called from such a
    thread inside a ``@workflow`` runs immediately, like a call outside a
    workflow, and is not recorded in the graph. Call tasks from the workflow
    function's own thread.

    Args:
        func: The function to decorate.
        name: Display name for the task. Defaults to function name. Recorded
            on the graph's ``TaskConfig`` only; it is not sent to Temporal,
            which sees the function name.
        executor: Reserved. Recorded on the graph's ``TaskConfig`` for
            introspection but not consulted when dispatching: the Temporal
            workflow input carries no executor and ``execute_task`` has no
            executor parameter, so every task runs the same way whatever
            this says. It does not select a backend or supply credentials;
            see ``marqov.workflows`` for how provider credentials reach a task.
        retries: Number of retry attempts on failure, zero or more.
        timeout: Maximum time for one attempt in seconds, finite and above zero.

    Returns:
        Decorated function that behaves as a task.

    Example:
        >>> @task
        ... def add(x, y):
        ...     return x + y
        >>>
        >>> # Outside workflow: executes normally
        >>> result = add(1, 2)  # Returns 3
        >>>
        >>> @task(timeout=600)
        ... async def measure(circuit):
        ...     return await executor.run(circuit)
        >>>
        >>> # Outside workflow, an async @task must be awaited or driven
        >>> # explicitly: measure(circuit) alone returns a coroutine.
        >>> import asyncio
        >>> result = asyncio.run(measure(circuit))
    """

    def decorator(fn: F) -> F:
        config = TaskConfig(
            name=name or fn.__name__,
            executor=executor,
            retries=retries,
            timeout_seconds=timeout,
        )

        # Serialize the function LAZILY — only when a task actually builds a graph
        # node, and cache the result so it is computed at most once per task.
        #
        # Serializing eagerly here (at decoration time) was an import-time landmine:
        # cloudpickle serializes local/closure functions BY VALUE, walking the
        # function's referenced globals and closure by hand. In a heavy-import
        # environment that deep traversal can overflow the recursion limit — a
        # catchable RecursionError on Linux, a hard C-stack segfault on macOS / musl
        # — and it fired for EVERY @task the moment its module was imported, whether
        # or not the task was ever dispatched. Deferring to graph-build means
        # importing a module full of @task functions pickles nothing; the cost (and
        # the residual by-value risk for genuinely local functions) moves to the point
        # a workflow graph is actually built.
        _func_ref_cache: list[str] = []

        def _func_ref() -> str:
            if not _func_ref_cache:
                _func_ref_cache.append(
                    base64.b64encode(cloudpickle.dumps(fn)).decode("utf-8")
                )
            return _func_ref_cache[0]

        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Check if we're inside an active lattice
            graph = get_active_graph()

            if graph is not None:
                # Inside lattice: create graph node, don't execute
                dependencies = extract_dependencies(args, kwargs)

                node_id = generate_node_id()
                node_args = [_serialize_arg(arg) for arg in args]
                node_kwargs = {k: _serialize_arg(v) for k, v in kwargs.items()}
                # Before the encoder runs, so it never sees a call that then
                # fails to become a node.
                func_ref = _func_ref()
                # Record the arguments now, with the one encoder in force, so a
                # later change to the caller's objects cannot change what this
                # call's consumer receives. Nothing is decoded here.
                snapshot = _snapshot_call(
                    graph,
                    TaskCall(
                        node_id=node_id,
                        func_name=fn.__name__,
                        args=node_args,
                        kwargs=node_kwargs,
                        dependencies=tuple(dependencies),
                        graph=graph,
                    ),
                )

                node = TaskNode(
                    id=node_id,
                    func_name=fn.__name__,
                    func_ref=func_ref,
                    args=node_args,
                    kwargs=node_kwargs,
                    config=config,
                    dependencies=dependencies,
                    snapshot=snapshot,
                )

                return TaskProxy(node, graph)
            else:
                # Outside lattice: execute directly
                return fn(*args, **kwargs)

        # Mark as task for introspection.
        # NB: no eager `_task_func_ref` attribute — it was write-only (zero readers
        # in the SDK or the platform) and computing it here would defeat the lazy
        # serialization above (cloudpickle by-value recursion at graph-build for
        # local @task fns under heavy imports).
        wrapper._is_task = True  # type: ignore
        wrapper._task_config = config  # type: ignore

        return wrapper  # type: ignore

    if func is not None:
        return decorator(func)
    return decorator


class WorkflowDispatch:
    """Handle for dispatching a workflow.

    This object is returned when a @workflow function is called. It contains
    the transport graph and can be used to:
    - Visualize the workflow
    - Dispatch to Temporal for durable execution
    - Get the result
    """

    def __init__(
        self,
        graph: TransportGraph,
        name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        captured_result: Any = _NO_CAPTURE_RESULT,
    ) -> None:
        """Initialize the dispatch handle.

        Args:
            graph: The transport graph for this workflow.
            name: Name of the workflow.
            args: Original arguments passed to the workflow.
            kwargs: Original keyword arguments passed to the workflow.
        """
        self.graph = graph
        self.name = name
        self._args = args
        self._kwargs = kwargs
        self._captured_result = captured_result

    def capture(self) -> WorkflowCapture:
        """Export this already-built graph and its complete return structure.

        No workflow body is rerun and no task is submitted. The returned object
        contains executable material; an adapter must select an appropriate
        isolated runtime and artifact codec. This is not the legacy Temporal
        JSON transport and does not change run()/start() result semantics.
        """
        from marqov.workflows.capture import capture_output

        if self._captured_result is _NO_CAPTURE_RESULT:
            raise ValueError("Dispatch has no captured return value")
        return capture_output(self.graph, self._captured_result)

    def visualize(self) -> str:
        """Return DOT format graph visualization.

        Returns:
            DOT format string that can be rendered with graphviz.
        """
        return self.graph.to_dot()

    def get_parallel_groups(self) -> list[list[str]]:
        """Get groups of tasks that can run in parallel.

        Returns:
            List of parallel execution groups (node IDs).
        """
        return self.graph.get_parallel_groups()

    def _prepare_workflow_input(self) -> dict[str, Any]:
        """Prepare the workflow input as pure JSON-serializable data.

        This pre-computes execution levels and serializes all node data
        so the workflow only receives primitive types (no marqov imports needed).
        Task arguments are encoded by ``_transport_arg``: non-JSON values (a
        ``Circuit``, an array) travel as ``__cloudpickle__`` envelopes that
        only the task child unpickles.

        Returns:
            Dictionary with nodes, execution_levels, and output_nodes.

        Raises:
            TypeError: If a task argument cannot be cloudpickled, or hides a
                task result inside a set, frozenset or object attribute; the
                message names the task and the argument position or keyword.
            ValueError: If an encoded task argument's JSON, or a node's args
                and kwargs together, exceed ``activity.MAX_RESULT_BYTES``
                (2 MB); the message names the task, and the argument position
                or keyword or the total.
        """
        # Get execution levels (parallel groups)
        execution_levels = self.graph.get_execution_order()

        # Serialize all nodes as dicts
        nodes: dict[str, dict[str, Any]] = {}
        for node_id, node in self.graph.nodes.items():
            if node.snapshot is not None:
                # Recorded when the task was called.
                args, kwargs = _recorded_inputs(node, node.snapshot)
            else:
                # A node built by hand: encode it now.
                args, kwargs = _transport_inputs(node.func_name, node.args, node.kwargs)
            nodes[node_id] = {
                "node_id": node.id,
                "func_name": node.func_name,
                "func_ref": node.func_ref,
                "args": args,
                "kwargs": kwargs,
                "retries": node.config.retries,
                "timeout_seconds": node.config.timeout_seconds,
                "dependencies": node.dependencies,
            }

        return {
            "nodes": nodes,
            "execution_levels": execution_levels,
            "output_nodes": self.graph.output_nodes,
        }

    async def run(self, client: Any, task_queue: str = "marqov-workflows") -> Any:
        """Execute the lattice workflow on Temporal.

        Args:
            client: Temporal client connection.
            task_queue: Temporal task queue name.

        Returns:
            The workflow's output, decoded in this process: a single output
            node yields that task's return value, several output nodes yield a
            dict keyed by node ID, and a workflow with no output nodes yields
            a dict of every node's result. JSON values (None, bool, int,
            float, str, list, dict with str keys) come back as-is, with tuples
            (namedtuples included) as lists and NumPy bool/integer/float
            scalars as Python bool/int/float. Any other return value (a
            dataclass, an ``ExecutionResult``, an array, a dict with a
            non-str key) travels as cloudpickle bytes and is unpickled here,
            so the classes it needs must be importable by the caller.
        """
        import json
        import uuid

        from marqov.workflows.activity import _deserialize_value
        from marqov.workflows.temporal_workflow import JobWorkflow

        # Prepare pure JSON input (no marqov objects)
        workflow_input = self._prepare_workflow_input()

        # Generate workflow ID
        workflow_id = f"{self.name}-{uuid.uuid4().hex[:8]}"

        # Start workflow
        await client.start_workflow(
            JobWorkflow.run,
            args=[workflow_input],
            id=workflow_id,
            task_queue=task_queue,
        )

        # Wait for result
        handle = client.get_workflow_handle(workflow_id)
        result_json = await handle.result()

        # Deserialize result — unwrap enriched format for backward compat
        parsed = json.loads(result_json)
        if isinstance(parsed, dict) and "result" in parsed and "_workflow_metadata" in parsed:
            return _deserialize_value(parsed["result"])
        return _deserialize_value(parsed)

    async def start_with_ids(self, client: Any, task_queue: str = "marqov-workflows") -> tuple[Any, str, str]:
        """Start workflow and return handle with IDs, without waiting for result.

        Use this when you need the workflow_id before the workflow completes
        (e.g., to store it in the database for cancellation support).

        Args:
            client: Temporal client connection.
            task_queue: Temporal task queue name.

        Returns:
            Tuple of (handle, workflow_id, run_id). Call `await handle.result()`
            to get the workflow result when ready.
        """
        import uuid

        from marqov.workflows.temporal_workflow import JobWorkflow

        # Prepare pure JSON input (no marqov objects)
        workflow_input = self._prepare_workflow_input()

        # Generate workflow ID
        workflow_id = f"{self.name}-{uuid.uuid4().hex[:8]}"

        # Start workflow — returns handle immediately
        handle = await client.start_workflow(
            JobWorkflow.run,
            args=[workflow_input],
            id=workflow_id,
            task_queue=task_queue,
        )

        run_id = handle.first_execution_run_id

        return handle, workflow_id, run_id

    async def run_with_ids(self, client: Any, task_queue: str = "marqov-workflows") -> tuple[Any, str, str]:
        """Execute workflow and return result with workflow IDs.

        Args:
            client: Temporal client connection.
            task_queue: Temporal task queue name.

        Returns:
            Tuple of (result, workflow_id, run_id) for tracking and debugging.
            ``result`` is the enriched dict, ``{"result": ..., "_workflow_metadata": ...}``,
            with ``result["result"]`` decoded as described in :meth:`run`.
        """
        import json

        from marqov.workflows.activity import _deserialize_value

        handle, workflow_id, run_id = await self.start_with_ids(client, task_queue)

        # Wait for result
        result_json = await handle.result()

        # Deserialize result — return full enriched dict (metadata included)
        parsed = json.loads(result_json)
        if isinstance(parsed, dict) and "result" in parsed and "_workflow_metadata" in parsed:
            parsed["result"] = _deserialize_value(parsed["result"])

        return parsed, workflow_id, run_id

    async def dispatch(self, client: Any, task_queue: str = "marqov-workflows") -> str:
        """Submit the workflow to Temporal without waiting.

        Args:
            client: Temporal client connection.
            task_queue: Temporal task queue name.

        Returns:
            Workflow ID that can be used to check status/get result later.
        """
        import uuid

        from marqov.workflows.temporal_workflow import JobWorkflow

        # Prepare pure JSON input (no marqov objects)
        workflow_input = self._prepare_workflow_input()

        # Generate workflow ID
        workflow_id = f"{self.name}-{uuid.uuid4().hex[:8]}"

        # Start workflow (don't wait)
        await client.start_workflow(
            JobWorkflow.run,
            args=[workflow_input],
            id=workflow_id,
            task_queue=task_queue,
        )

        return workflow_id

    def __repr__(self) -> str:
        """Return string representation."""
        return f"WorkflowDispatch({self.name}, nodes={len(self.graph)}, parallel_groups={len(self.get_parallel_groups())})"


@overload
def workflow[F: Callable[..., Any]](func: F) -> Callable[..., WorkflowDispatch]: ...


@overload
def workflow(
    *,
    name: str | None = None,
) -> Callable[[F], Callable[..., WorkflowDispatch]]: ...


def workflow[F: Callable[..., Any]](
    func: F | None = None,
    *,
    name: str | None = None,
) -> Callable[..., WorkflowDispatch] | Callable[[F], Callable[..., WorkflowDispatch]]:
    """Decorator to mark a function as a workflow.

    Workflows are functions that compose tasks. When a workflow
    is called, it doesn't execute the tasks immediately. Instead, it:
    1. Creates a new transport graph
    2. Executes the function in "graph building mode"
    3. Captures all task calls and their dependencies
    4. Returns a WorkflowDispatch object for execution

    Args:
        func: The function to decorate.
        name: Display name for the workflow. Defaults to function name.

    Returns:
        Decorated function that returns a WorkflowDispatch.

    Example:
        >>> @workflow(name="VQE-H2")
        ... def vqe_step(theta):
        ...     circuit = build(theta)
        ...     z0 = measure(circuit, "ZI")  # Parallel
        ...     z1 = measure(circuit, "IZ")  # Parallel
        ...     return compute(z0, z1)
        >>>
        >>> dispatch = vqe_step(0.5)
        >>> print(dispatch.visualize())  # Show graph
        >>> result = await dispatch.run(client)  # Execute
    """

    def decorator(fn: F) -> Callable[..., WorkflowDispatch]:
        workflow_name = name or fn.__name__

        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> WorkflowDispatch:
            # Create new transport graph
            graph = TransportGraph()
            _graph_capture[graph] = _argument_capture.get()

            # Enter workflow context
            previous_graph = get_active_graph()
            set_active_graph(graph)

            try:
                # Execute function - tasks will register nodes
                result = fn(*args, **kwargs)

                # Track output node(s), rejecting proxies from another invocation.
                if isinstance(result, TaskProxy):
                    outputs = [result]
                elif isinstance(result, (list, tuple)):
                    outputs = [item for item in result if isinstance(item, TaskProxy)]
                elif isinstance(result, dict):
                    outputs = [item for item in result.values() if isinstance(item, TaskProxy)]
                else:
                    outputs = []
                for output in outputs:
                    if output._graph is not graph or output.node_id not in graph.nodes:
                        raise ValueError("Workflow output references a different graph")
                if outputs:
                    graph.set_output_nodes([output.node_id for output in outputs])

            finally:
                # Restore previous graph (for nested workflows)
                set_active_graph(previous_graph)

            return WorkflowDispatch(
                graph=graph,
                name=workflow_name,
                args=args,
                kwargs=kwargs,
                captured_result=result,
            )

        # Mark as workflow for introspection
        wrapper._is_workflow = True  # type: ignore
        wrapper._workflow_name = workflow_name  # type: ignore

        return wrapper

    if func is not None:
        return decorator(func)
    return decorator
