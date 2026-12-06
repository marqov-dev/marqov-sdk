"""Transport graph for capturing task dependencies.

The transport graph is a directed acyclic graph (DAG) that captures the
dependencies between task calls in a workflow. It enables:
- Automatic parallelization of independent tasks
- Visualization of workflow structure
- Serialization for Temporal transport

Example:
    >>> @task
    ... def add(x, y): return x + y
    >>>
    >>> @workflow
    ... def compute():
    ...     a = add(1, 2)
    ...     b = add(3, 4)  # Independent of a
    ...     c = add(a, b)  # Depends on a and b
    ...     return c
    >>>
    >>> dispatch = compute()
    >>> levels = dispatch.graph.get_execution_order()
    >>> # levels == [['node_a', 'node_b'], ['node_c']]
"""

from __future__ import annotations

import numbers
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

# Context variable for tracking active workflow graph
_active_graph: ContextVar[TransportGraph | None] = ContextVar("active_graph", default=None)


def get_active_graph() -> TransportGraph | None:
    """Get the currently active transport graph, if any."""
    return _active_graph.get()


def set_active_graph(graph: TransportGraph | None) -> None:
    """Set the active transport graph."""
    _active_graph.set(graph)


# maximum_attempts is an int32 holding retries + 1.
_MAX_RETRIES = 2**31 - 2
# The range of the protobuf Duration a timeout travels in.
_MAX_TIMEOUT_SECONDS = 315_576_000_000


def _temporal_seconds(value: Any) -> float:
    """Return a timeout as JSON-ready float seconds Temporal can represent."""
    message = f"timeout must be finite, above zero and under 10000 years, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(message)  # noqa: TRY004 - callers catch ValueError for any bad timeout
    try:
        seconds = float(value)
    except OverflowError:
        raise ValueError(message) from None
    # NaN fails the range check; a value that rounds to zero fails the timedelta.
    if not 0 < seconds <= _MAX_TIMEOUT_SECONDS or not timedelta(seconds=seconds):
        raise ValueError(message)
    return seconds


@dataclass
class TaskConfig:
    """Configuration for a task.

    Attributes:
        name: Display name for the task. Graph-local: not sent to Temporal.
        executor: Reserved. Recorded for introspection; not consulted when
            dispatching (see ``marqov.workflows.task``).
        retries: Number of retry attempts on failure, zero or more.
        timeout_seconds: Maximum time for one attempt, finite and above zero.
    """

    name: str
    executor: str = "local"
    retries: int = 0
    timeout_seconds: float = 300.0

    def __post_init__(self) -> None:
        # Temporal reads maximum_attempts=0 as unlimited, so retries=-1 would
        # retry forever. Anything else Temporal cannot represent raises inside
        # the workflow, which wedges its workflow task rather than failing it.
        retries = self.retries
        if (
            isinstance(retries, bool)
            or not isinstance(retries, numbers.Integral)
            or not 0 <= retries <= _MAX_RETRIES
        ):
            raise ValueError(f"retries must be an integer from 0 to {_MAX_RETRIES}, got {retries!r}")
        self.retries = int(retries)
        self.timeout_seconds = _temporal_seconds(self.timeout_seconds)


TEMPORAL_ARGUMENT_ENCODER = "marqov.temporal/1"
_MAX_ERROR_MESSAGE = 8192
_PLAIN_ARGUMENT_TYPES = (str, bytes, int, float, bool, type(None))


def _plain_text(make: Any, fallback: str) -> str:
    """Return ``make()`` as an exact built-in ``str``, truncated, or ``fallback``.

    ``str()`` may return a ``str`` subclass, which could hold a reference to
    the exception or misbehave when sliced. ``str.__str__`` gives an exact
    copy without calling the subclass.
    """
    try:
        text = make()
        if not isinstance(text, str):
            return fallback
        return str.__str__(text)[:_MAX_ERROR_MESSAGE]
    except Exception:  # noqa: BLE001 - any failure to read it gives the fallback
        return fallback


def _plain_arguments(exc: BaseException) -> tuple[Any, ...] | None:
    """Return an exception's ``args`` if every one is an exact plain value and they are small."""
    try:
        args = exc.args
        if type(args) is not tuple or any(type(arg) not in _PLAIN_ARGUMENT_TYPES for arg in args):
            return None
        size = sum(
            len(arg)
            if type(arg) in (str, bytes)
            else arg.bit_length() // 8 + 8
            if type(arg) is int
            else 8
            for arg in args
        )
        return args if size <= _MAX_ERROR_MESSAGE else None
    except Exception:  # noqa: BLE001 - unreadable args are not kept
        return None


@dataclass(frozen=True)
class TaskCall:
    """One task call, as handed to an argument encoder when the call is made.

    Attributes:
        node_id: ID the call's graph node will have.
        func_name: Name of the task function.
        args: Positional arguments, with other tasks' results replaced by
            ``{"__proxy__": True, "node_id": ...}`` placeholders. Opaque
            objects are the caller's own.
        kwargs: Keyword arguments, in the same form.
        dependencies: IDs of the nodes this call depends on.
        graph: The graph the call is being recorded in, so an encoder can keep
            its own state per graph (hold it weakly: a workflow built inside
            another and discarded should be free to go).
    """

    node_id: str
    func_name: str
    args: list[Any]
    kwargs: dict[str, Any]
    dependencies: tuple[str, ...]
    graph: TransportGraph | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ArgumentSnapshot:
    """What an argument encoder recorded for one task call, at the call.

    Attributes:
        encoder: Name of the encoder that ran, or None if capture was
            switched off for this call.
        status: ``"ok"``, ``"failed"`` or ``"absent"`` (capture switched off).
        value: What the encoder returned. The SDK never decodes it.
        error_type: For a failure, the exception's type name: a bare name for
            a built-in exception, ``module.qualname`` otherwise.
        error_message: For a failure, the exception's message as plain text,
            truncated to 8192 characters.
        error_args: For a failure, the exception's ``args`` if they are all
            plain values (str, bytes, int, float, bool, None) and small, else
            None.
        dependencies: The call's dependency IDs when it was made.

    A failure keeps plain values only, never the exception object, so it holds
    no traceback, frame or caller object.
    """

    encoder: str | None
    status: str
    value: Any = None
    error_type: str | None = None
    error_message: str | None = None
    dependencies: tuple[str, ...] = ()
    error_args: tuple[Any, ...] | None = None

    @classmethod
    def failure(
        cls, encoder: str, exc: BaseException, dependencies: tuple[str, ...], value: Any = None
    ) -> ArgumentSnapshot:
        """Record an encoder failure as plain values."""
        kind = type(exc)
        module = _plain_text(lambda: kind.__module__, "")
        qualname = _plain_text(lambda: kind.__qualname__, "Exception")
        return cls(
            encoder=encoder,
            status="failed",
            value=value,
            error_type=qualname if module == "builtins" else f"{module}.{qualname}",
            error_message=_plain_text(lambda: str(exc), "<message unavailable>"),
            dependencies=dependencies,
            error_args=_plain_arguments(exc),
        )

    def error(self) -> Exception:
        """Build a new exception for a recorded failure.

        A built-in exception type is rebuilt from its recorded plain ``args``
        when it has them, else from its message. Attributes that are not part
        of ``args`` (an ``OSError``'s ``filename``, for example) and the
        original cause chain are not kept. Any other type, or a built-in that
        cannot be rebuilt, becomes a ``TypeError`` whose message starts with
        the original type's name.
        """
        import builtins

        message = self.error_message or ""
        name = self.error_type or "Exception"
        kind = getattr(builtins, name, None) if "." not in name else None
        if isinstance(kind, type) and issubclass(kind, Exception):
            for args in (self.error_args, (message,)):
                if args is None:
                    continue
                try:
                    return kind(*args)
                except Exception:  # noqa: BLE001, S112 - try the next way to rebuild it
                    continue
        return TypeError(f"{name}: {message}")


@dataclass
class TaskNode:
    """Represents a task call in the transport graph.

    Attributes:
        id: Unique identifier for this node.
        func_name: Name of the function being called.
        func_ref: Serialized function reference (base64 cloudpickle).
        args: Positional arguments (may contain serialized proxies).
        kwargs: Keyword arguments (may contain serialized proxies).
        config: Task configuration.
        dependencies: IDs of nodes this node depends on.
        snapshot: What the argument encoder recorded when the task was called,
            or None for a node built by hand.

    ``args`` and ``kwargs`` hold the caller's own objects (the capture
    contract). A ``@task`` call also records ``snapshot``, and a consumer that
    promises call-time values reads that: a change to an argument object after
    the call, an edit to ``args`` or ``kwargs``, or
    ``dataclasses.replace(node, args=...)`` does not change the snapshot. To
    have a node's ``args`` and ``kwargs`` encoded at dispatch instead, set its
    ``snapshot`` to None. ``snapshot`` does not take part in equality.
    """

    id: str
    func_name: str
    func_ref: str  # base64 encoded cloudpickle
    args: list[Any]
    kwargs: dict[str, Any]
    config: TaskConfig
    dependencies: list[str] = field(default_factory=list)
    snapshot: ArgumentSnapshot | None = field(default=None, repr=False, compare=False)


class TaskProxy:
    """Proxy returned when a task is called inside a workflow.

    Instead of executing the function, calling a task inside a workflow
    returns this proxy object. The proxy registers itself in the transport
    graph and tracks dependencies.

    When used as an argument to another task, the dependency is automatically
    captured in the transport graph.
    """

    def __init__(self, node: TaskNode, graph: TransportGraph) -> None:
        """Initialize the proxy.

        Args:
            node: The task node this proxy represents.
            graph: The transport graph to register with.
        """
        self._node = node
        self._graph = graph
        graph.add_node(node)

    @property
    def node_id(self) -> str:
        """Return the node ID for this proxy."""
        return self._node.id

    def __repr__(self) -> str:
        """Return string representation."""
        return f"TaskProxy({self._node.func_name}, id={self._node.id})"

    def __bool__(self) -> bool:
        """An unresolved result cannot select a Python control-flow branch."""
        raise TypeError("Cannot use an unresolved task result as a boolean")


class TransportGraph:
    """Directed acyclic graph of task dependencies.

    The graph captures which tasks depend on which other tasks,
    enabling automatic parallelization of independent tasks.
    """

    def __init__(self) -> None:
        """Initialize an empty transport graph."""
        self.nodes: dict[str, TaskNode] = {}
        self.edges: list[tuple[str, str]] = []  # (from_id, to_id)
        self.output_nodes: list[str] = []
        # Long encoded payload strings, so equal ones are held once (see
        # decorators._own_encoding).
        self.payloads: dict[str, str] = {}

    def add_node(self, node: TaskNode) -> None:
        """Add a node to the graph.

        Args:
            node: The task node to add.

        Raises:
            ValueError: If the node ID is already in the graph.
        """
        if node.id in self.nodes:
            existing = self.nodes[node.id]
            raise ValueError(
                f"Duplicate node id '{node.id}' for '{node.func_name}'; "
                f"already used by '{existing.func_name}'"
            )
        self.nodes[node.id] = node
        # Add edges from dependencies to this node
        for dep_id in node.dependencies:
            self.edges.append((dep_id, node.id))

    def set_output_node(self, node_id: str) -> None:
        """Set the output node of the workflow.

        Args:
            node_id: ID of the node that produces the final output.
        """
        self.output_nodes = [node_id]

    def set_output_nodes(self, node_ids: list[str]) -> None:
        """Set multiple output nodes.

        Args:
            node_ids: IDs of nodes that produce final outputs.
        """
        self.output_nodes = node_ids

    def get_execution_order(self) -> list[list[str]]:
        """Return nodes grouped by execution level.

        Nodes within the same level can run in parallel since they have
        no dependencies on each other. Levels must be executed in order.

        Returns:
            List of levels, where each level is a list of node IDs that
            can execute in parallel.

        Raises:
            ValueError: If an output or dependency is missing, or a cycle is detected.
        """
        for output_id in self.output_nodes:
            if output_id not in self.nodes:
                raise ValueError(f"Output node '{output_id}' is not in the graph")
        for node_id, node in self.nodes.items():
            for dep_id in node.dependencies:
                if dep_id not in self.nodes:
                    raise ValueError(
                        f"Node '{node_id}' dependency '{dep_id}' is not in the graph"
                    )
        for from_id, to_id in self.edges:
            if from_id not in self.nodes:
                raise ValueError(
                    f"Node '{to_id}' dependency '{from_id}' is not in the graph"
                )
            if to_id not in self.nodes:
                raise ValueError(
                    f"Depending node '{to_id}' is not in the graph "
                    f"for dependency '{from_id}'"
                )

        if not self.nodes:
            return []

        # Build adjacency list for predecessors
        predecessors: dict[str, set[str]] = {nid: set() for nid in self.nodes}
        for from_id, to_id in self.edges:
            predecessors[to_id].add(from_id)

        levels: list[list[str]] = []
        remaining = set(self.nodes.keys())

        while remaining:
            # Nodes with no remaining dependencies can run in parallel
            ready = [
                nid
                for nid in remaining
                if all(pred not in remaining for pred in predecessors[nid])
            ]

            if not ready:
                raise ValueError("Cycle detected in transport graph")

            levels.append(ready)
            remaining -= set(ready)

        return levels

    def get_parallel_groups(self) -> list[list[str]]:
        """Alias for get_execution_order.

        Returns:
            List of parallel execution groups.
        """
        return self.get_execution_order()

    def to_dict(self) -> dict[str, Any]:
        """Serialize graph for Temporal workflow input.

        Returns:
            Dictionary representation of the graph.
        """
        return {
            "nodes": {
                nid: {
                    "id": node.id,
                    "func_name": node.func_name,
                    "func_ref": node.func_ref,
                    "args": node.args,
                    "kwargs": node.kwargs,
                    "config": {
                        "name": node.config.name,
                        "executor": node.config.executor,
                        "retries": node.config.retries,
                        "timeout_seconds": node.config.timeout_seconds,
                    },
                    "dependencies": node.dependencies,
                }
                for nid, node in self.nodes.items()
            },
            "edges": self.edges,
            "output_nodes": self.output_nodes,
        }

    def to_dot(self) -> str:
        """Generate DOT format for visualization.

        Returns:
            DOT format string for graphviz.
        """
        lines = ["digraph workflow {", "  rankdir=TB;"]

        for nid, node in self.nodes.items():
            label = node.func_name
            if nid in self.output_nodes:
                lines.append(f'  "{nid}" [label="{label}" style=filled fillcolor=lightblue];')
            else:
                lines.append(f'  "{nid}" [label="{label}"];')

        for src, dst in self.edges:
            lines.append(f'  "{src}" -> "{dst}";')

        lines.append("}")
        return "\n".join(lines)

    def __len__(self) -> int:
        """Return number of nodes in the graph."""
        return len(self.nodes)

    def __repr__(self) -> str:
        """Return string representation."""
        return f"TransportGraph(nodes={len(self.nodes)}, edges={len(self.edges)})"


def generate_node_id() -> str:
    """Generate a unique node ID.

    Returns:
        Full UUID4 hex identifier (32 characters).
    """
    return uuid.uuid4().hex


def extract_dependencies(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[str]:
    """Extract unique node IDs recursively from TaskProxy arguments.

    Traverses the same list, tuple and dictionary-value containers as argument
    serialization, preserving first occurrence order. Cyclic containers fail
    explicitly; custom objects are opaque leaves.

    Args:
        args: Positional arguments that may contain proxies.
        kwargs: Keyword arguments that may contain proxies.

    Returns:
        List of node IDs that this task depends on.
    """
    deps: list[str] = []

    seen: set[str] = set()
    active: set[int] = set()

    def visit(value: Any) -> None:
        if isinstance(value, TaskProxy):
            if value.node_id not in seen:
                seen.add(value.node_id)
                deps.append(value.node_id)
        elif isinstance(value, (list, tuple, dict)):
            identity = id(value)
            if identity in active:
                raise ValueError("Cyclic task argument containers are not supported")
            active.add(identity)
            try:
                for item in value.values() if isinstance(value, dict) else value:
                    visit(item)
            finally:
                active.remove(identity)

    visit(args)
    visit(kwargs)

    return deps
