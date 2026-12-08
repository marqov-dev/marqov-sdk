"""Quantinuum executor for running circuits on Quantinuum devices.

This module provides QuantinuumExecutor for executing quantum circuits on Quantinuum devices.

"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

from marqov.executors._params import validate_seconds
from marqov.executors.base import (
    BaseExecutor,
    DeviceStatus,
    ExecutionResult,
    reject_unsupported_options,
)

if TYPE_CHECKING:
    from pytket import Circuit as TketCircuit
    from pytket.extensions.quantinuum import QuantinuumBackend
    from pytket.extensions.quantinuum.backends.api_wrappers import QuantinuumAPI
    from pytket.extensions.quantinuum.backends.quantinuum import (
        QuantinuumBackendCompilationConfig,
    )

    from marqov.circuits import Circuit

@dataclass
class QuantinuumExecutorConfig:
    """Configuration for Quantinuum executor.

    Attributes: 
        device_name: Name of the Quantinuum device.
        label: Label for the job.
        simulator: Simulator type.
        group: Group for the job.
        provider: Provider for the job.
        machine_debug: Whether to enable machine debug.
        api_handler: API handler for the job.
        compilation_config: Compilation configuration for the job.
        options: Options for the job.
        poll_interval_seconds: Currently unused. `execute()` blocks
                                synchronously on `backend.get_result()`
                                rather than polling.
        timeout_seconds: Timeout for the job.
        optimisation_level: Optimisation level for the job.
    """

    device_name: str
    label: str = "job"  # not str | None — pytket expects str
    simulator: str = "state-vector"
    group: str | None = None
    provider: str | None = None
    machine_debug: bool = False
    api_handler: QuantinuumAPI | None = None  # optional, use default
    compilation_config: QuantinuumBackendCompilationConfig | None = None
    options: dict[str, Any] = field(default_factory=dict)

    poll_interval_seconds: float = 2.0
    timeout_seconds: float | None = 300.0
    optimisation_level: int = 2

    def __post_init__(self) -> None:
        if self.timeout_seconds is not None:
            self.timeout_seconds = validate_seconds("timeout_seconds", self.timeout_seconds)

# Options forwarded to pytket's process_circuit, which ignores keys it does not
# read, so anything outside this set raises instead. Derived from what
# pytket-quantinuum 0.59.1 QuantinuumBackend.process_circuits actually reads
# (valid_check plus its kwargs.get calls), not from its docstring, which also
# lists group, pytketpass, options, request_options and max_cost; that version
# never reads them per call. Re-derive this set on any pytket-quantinuum floor bump.
FORWARDED_EXECUTE_OPTIONS = frozenset({
    "valid_check", "postprocess", "simplify_initial", "noisy_simulation",
    "wasm_file_handler", "language", "leakage_detection", "n_leakage_detection_qubits",
    "seed", "multithreading",
})


class QuantinuumExecutor(BaseExecutor):
    """Execute circuits on Quantinuum devices.

    Supports both state-vector, stabilizer.

    Example:
        >>> config = QuantinuumExecutorConfig(
        ...     device_name="H2-1",
        ...     simulator="state-vector",
        ... )
        >>> executor = QuantinuumExecutor(config)
        >>> result = await executor.execute(circuit, shots=1000)
        >>> print(result.counts)  # {"00": ~500, "11": ~500}
    """

    def __init__(self, config: QuantinuumExecutorConfig) -> None:
        """Initialize QuantinuumExecutor.

        Args:
            config: Executor configuration including device settings.
        """
        self.config = config
        self._api_handler = self.config.api_handler 
        self._backend: QuantinuumBackend | None = None
        self._current_job_id: str | None = None

    def _get_backend_sync(self) -> QuantinuumBackend:
        """Get or create the Quantinuum backend (synchronous).

        Returns:
            QuantinuumBackend instance.
        """
        from pytket.extensions.quantinuum import QuantinuumBackend
        from pytket.extensions.quantinuum.backends.api_wrappers import QuantinuumAPI
        
        if self._backend is None:
            api_handler = self._api_handler or QuantinuumAPI()
            self._backend = QuantinuumBackend(
                device_name=self.config.device_name,
                label=self.config.label,
                simulator=self.config.simulator,
                group=self.config.group,
                provider=self.config.provider,
                machine_debug=self.config.machine_debug,
                api_handler=api_handler,
                compilation_config=self.config.compilation_config,
                **self.config.options,
            )
        return self._backend

    async def _get_backend(self) -> QuantinuumBackend:
        """Get or create the Quantinuum backend (async wrapper).

        Returns:
            QuantinuumBackend instance.
        """

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(self._get_backend_sync))

    def _run_sync(
        self,
        backend: QuantinuumBackend,
        tket_circuit: TketCircuit,
        shots: int,
        **kwargs: Any,
    ) -> tuple[Any, str]:
        """Compile, submit, and retrieve results (synchronous)."""
        compiled = backend.get_compiled_circuit(
            tket_circuit, optimisation_level=self.config.optimisation_level
        )
        handle = backend.process_circuit(compiled, n_shots=shots, **kwargs)
        job_id = backend.get_jobid(handle)
        get_result_kwargs: dict[str, Any] = {}
        if self.config.timeout_seconds is not None:
            get_result_kwargs["timeout"] = self.config.timeout_seconds
        result = backend.get_result(handle, **get_result_kwargs)
        return result, job_id

    @staticmethod
    def _pytket_counts_to_bitstring(counts_dict: Mapping[Any, int]) -> dict[str, int]:
        """Convert tuples or bitstrings to a dictionary of bitstrings.
        Args:
            counts_dict: Dictionary of tuples to convert.
        Returns:
            Dictionary of bitstrings to counts.
        """     
        return {
            key if isinstance(key, str) else "".join(str(b) for b in key): count
            for key, count in counts_dict.items()
        }

        

    async def execute(
        self,
        circuit: Circuit,
        shots: int = 1000,
        **kwargs: Any,
    ) -> ExecutionResult:
        """Execute a circuit on the Quantinuum backend.

        Args:
            circuit: The circuit to execute.
            shots: Number of measurement shots.
            **kwargs: Forwarded to pytket's ``process_circuit``. Only the
                options in ``FORWARDED_EXECUTE_OPTIONS`` (the ones
                pytket-quantinuum 0.59.1 ``process_circuits`` actually reads)
                are accepted; pytket ignores unknown keys, so any other option
                raises TypeError before the backend is initialized. That
                includes ``api_handler``, ``group`` and ``options``, which
                pytket reads only when the backend is constructed: use
                ``QuantinuumExecutorConfig.api_handler``, ``.group`` and
                ``.options`` (passed as backend constructor keywords) instead.

        Returns:
            ExecutionResult with measurement counts and metadata.

        Raises:
            TypeError: If an option outside ``FORWARDED_EXECUTE_OPTIONS`` is supplied.
        """
        reject_unsupported_options(
            "QuantinuumExecutor.execute()", kwargs, FORWARDED_EXECUTE_OPTIONS
        )
        circuit = self._validate_circuit(circuit)
        loop = asyncio.get_running_loop()
        start_time = time.perf_counter()

        backend = await self._get_backend()
        tket_circuit = circuit.to_pytket()
        if tket_circuit.n_bits == 0:
            # Marqov's Circuit IR carries no measurements, so `to_pytket()`
            # yields a unitary-only circuit with zero classical bits and
            # nothing to read out. Every executor here adds its own
            # measurements; pytket's `measure_all` adds a `c` register and
            # measures q[i] into c[i], which keeps qubit 0 as the leftmost
            # bit of the counts keys. Guarded on `n_bits` so a future
            # measured IR is not measured twice.
            tket_circuit.measure_all()
        result, job_id = await loop.run_in_executor(
            None, partial(self._run_sync, backend, tket_circuit, shots, **kwargs)
        )
        wall_time = time.perf_counter() - start_time
        self._current_job_id = job_id
        counts = self._pytket_counts_to_bitstring(result.get_counts())
        return ExecutionResult(
            backend=self.config.device_name,
            counts=counts,
            execution_time_ms=wall_time * 1000,
            shots=shots,
            raw_result=result,
            metadata={
                "job_id": job_id,
                "device_name": self.config.device_name,
                "wall_time_ms": wall_time * 1000,
            },
        )

    _QUANTINUUM_STATUS_MAP: ClassVar[dict[str, str]] = {
        "online": "online",
        "available": "online",
        "active": "online",
        "offline": "offline",
        "unavailable": "offline",
        "retired": "offline",
    }

    def _get_device_state_sync(self) -> str:
        """Get raw device state from Quantinuum API."""
        from pytket.extensions.quantinuum import QuantinuumBackend
        from pytket.extensions.quantinuum.backends.api_wrappers import QuantinuumAPI

        api_handler = self._api_handler or QuantinuumAPI()
        return QuantinuumBackend.device_state(self.config.device_name, api_handler=api_handler)


    async def get_device_status(self) -> str:
        """Get current device status.

        Returns:
            Device status string (e.g., "online", "offline").
        """
        
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._get_device_state_sync)

    async def is_device_available(self) -> bool:
        """Check if device is available for execution.

        Returns:
            True if device is online, False otherwise.
        """
        status = await self.get_device_status()
        return status.lower() == "online"

    async def get_status(self) -> DeviceStatus:
        """Get live device status from Quantinuum."""
        try:
            raw = await self.get_device_status()
            status = self._QUANTINUUM_STATUS_MAP.get(raw.lower(), "maintenance")
            return DeviceStatus(
                status=status, queue_depth=None, queue_time_seconds=None
            )
        except Exception:  # noqa: BLE001 - an unreadable status maps to maintenance
            return DeviceStatus(
                status="maintenance", queue_depth=None, queue_time_seconds=None
            )
