"""IBM Quantum executor for running circuits on IBM Quantum Platform.

This module provides IBMExecutor for executing quantum circuits on IBM Quantum
processors via the Qiskit Runtime service, using the SamplerV2 primitive.

Supports IBM Quantum Open Plan (free tier) and paid plans. Key backends
include ibm_kingston (Heron r2, 133 qubits, 340k CLOPS).

Example:
    >>> from marqov.circuits import bell_state
    >>> from marqov.executors import IBMExecutor, IBMExecutorConfig
    >>>
    >>> config = IBMExecutorConfig(backend_name="ibm_kingston")
    >>> executor = IBMExecutor(config)
    >>> result = await executor.execute(bell_state(), shots=1000)
    >>> print(result.counts)  # {"00": ~500, "11": ~500}
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import numbers
import re
import time
import warnings
from dataclasses import dataclass, field
from functools import partial
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

from marqov.executors._blocking import BlockingCalls
from marqov.executors._counts import extract_sampler_counts
from marqov.executors.base import BaseExecutor, DeviceStatus, ExecutionResult

if TYPE_CHECKING:
    from marqov.circuits import Circuit


DEFAULT_IBM_CHANNEL = "ibm_quantum_platform"
RETIRED_IBM_CHANNEL = "ibm_quantum"

# The retired IBM Quantum instance form was "hub/group/project": exactly two
# slashes and no CRN prefix. IBM Cloud instances are CRNs ("crn:v1:...").
_LEGACY_INSTANCE_RE = re.compile(r"^[^/:]+/[^/:]+/[^/:]+$")


def normalize_ibm_connection(channel: str | None, instance: str | None) -> tuple[str, str | None]:
    """Normalise the IBM ``channel`` and ``instance`` values at every call site.

    This is the single place that decides what those two values mean, shared
    by :class:`IBMExecutorConfig`, :class:`~marqov.executors.factory.ExecutorFactory`
    and :class:`~marqov.device.MarqovDevice`, so a stored config written under
    the old defaults keeps working and a blank value never reaches the service.

    - ``channel``: ``None`` or ``""`` becomes ``ibm_quantum_platform``. The
      retired ``ibm_quantum`` channel is translated to ``ibm_quantum_platform``
      with a :class:`DeprecationWarning`. Any other value (``ibm_cloud``, or a
      future channel name) passes through untouched.
    - ``instance``: ``None`` or ``""`` becomes ``None``, which omits the kwarg
      so the service auto-discovers the instance from the token. The retired
      ``hub/group/project`` form is dropped to ``None`` with a
      :class:`DeprecationWarning`. Any other value (a CRN) passes through.

    Returns:
        ``(channel, instance)`` ready to pass to ``QiskitRuntimeService``.
    """
    if not channel:
        channel = DEFAULT_IBM_CHANNEL
    elif channel == RETIRED_IBM_CHANNEL:
        warnings.warn(
            f"IBM retired the {RETIRED_IBM_CHANNEL!r} channel and qiskit-ibm-runtime "
            f"rejects it; using {DEFAULT_IBM_CHANNEL!r} instead. Update your stored "
            f"config to channel={DEFAULT_IBM_CHANNEL!r}.",
            DeprecationWarning,
            stacklevel=3,
        )
        channel = DEFAULT_IBM_CHANNEL

    if not instance:
        instance = None
    elif _LEGACY_INSTANCE_RE.match(instance):
        warnings.warn(
            f"IBM retired the hub/group/project instance form ({instance!r}); "
            f"ignoring it. The service auto-discovers the instance from the token, "
            f"and a CRN is only needed when a token maps to more than one instance.",
            DeprecationWarning,
            stacklevel=3,
        )
        instance = None

    return channel, instance


@dataclass
class IBMExecutorConfig:
    """Configuration for IBM Quantum executor.

    Attributes:
        backend_name: IBM Quantum backend name (e.g., "ibm_kingston").
        channel: Service channel: "ibm_quantum_platform" (default) or
                 "ibm_cloud". The retired "ibm_quantum" channel is translated
                 to the default with a DeprecationWarning.
        instance: IBM Cloud instance CRN. Optional: when None the service
                  auto-discovers the instance from the token, so only pass
                  this when the token maps to more than one instance. The
                  retired "hub/group/project" form is dropped with a
                  DeprecationWarning.
        token: IBM Quantum API token. If None, uses saved credentials
               from QiskitRuntimeService.save_account().
        optimization_level: Transpiler optimization level (0-3).
        resilience_level: Must be 1 (the default); any other value raises
                           ValueError. SamplerV2's options have no
                           resilience level (it is an EstimatorV2 option),
                           so the executor cannot apply one. The value is
                           still recorded in the result metadata.
        poll_interval_seconds: Must be 2.0 (the default); any other value
                                raises ValueError. `execute()` waits on
                                `job.result()` rather than polling, so there
                                is no interval to apply; `timeout_seconds`
                                bounds the wait.
        timeout_seconds: Maximum time to wait for job completion. On timeout
                         the provider job is not cancelled, and the thread
                         blocked on `job.result()` outlives the timeout; the
                         caller is released without waiting for either.
    """

    backend_name: str
    channel: str = DEFAULT_IBM_CHANNEL
    instance: str | None = None
    token: str | None = field(default=None, repr=False)
    optimization_level: int = 1
    resilience_level: int = 1
    poll_interval_seconds: float = 2.0
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        self.channel, self.instance = normalize_ibm_connection(self.channel, self.instance)
        if not isinstance(self.backend_name, str) or not self.backend_name:
            raise ValueError("backend_name is required")
        if self.timeout_seconds is not None and (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        # Neither field changes execution; reject anything but the default
        # rather than silently ignore a setting the caller expects to apply.
        if self.resilience_level != 1:
            raise ValueError(
                f"resilience_level={self.resilience_level!r} is not supported: "
                "SamplerV2 has no resilience level option (it is an EstimatorV2 "
                "option), so IBMExecutor cannot apply one. Omit the field."
            )
        if self.poll_interval_seconds != 2.0:
            raise ValueError(
                f"poll_interval_seconds={self.poll_interval_seconds!r} is not supported: "
                "IBMExecutor waits on job.result() rather than polling. Omit the "
                "field; use timeout_seconds to bound the wait."
            )


class IBMExecutionError(RuntimeError):
    """Result retrieval failed or timed out for a submitted job; its ID is retained.

    Never triggers resubmission. Refusals the SDK makes on a result that did
    resolve (multiple classical registers, shot accounting) are not wrapped:
    they raise ``NotImplementedError`` or ``ValueError`` naming the job ID.
    Any other failure to decode a resolved result keeps its own type and gains
    a note naming the job ID.
    """

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        super().__init__(f"IBM job {job_id}: result unresolved; inspect it before retrying")


class IBMExecutor(BaseExecutor):
    """Execute circuits on IBM Quantum backends via Qiskit Runtime.

    Uses the SamplerV2 primitive for circuit execution. Supports both
    the IBM Quantum Open Plan (free, up to 10-180 min runtime) and paid plans.

    Example:
        >>> config = IBMExecutorConfig(
        ...     backend_name="ibm_kingston",
        ...     token="your-ibm-quantum-token",
        ... )
        >>> executor = IBMExecutor(config)
        >>> if await executor.is_device_available():
        ...     result = await executor.execute(circuit, shots=1000)
    """

    def __init__(self, config: IBMExecutorConfig) -> None:
        self.config = config
        self._service = None
        self._backend = None
        # Last-submitted job on this instance, for tracking only. Concurrent
        # calls overwrite it; each call's own job ID is on its result or error.
        self._current_job_id: str | None = None

    def _get_service_sync(self):
        """Get or create the QiskitRuntimeService (synchronous).

        Returns:
            QiskitRuntimeService instance.
        """
        if self._service is None:
            from qiskit_ibm_runtime import QiskitRuntimeService

            # config.channel and config.instance are already normalised by
            # IBMExecutorConfig.__post_init__; instance is None unless a CRN
            # was supplied, and an absent instance must be omitted so the
            # service auto-discovers it from the token.
            kwargs: dict[str, Any] = {"channel": self.config.channel}
            if self.config.instance:
                kwargs["instance"] = self.config.instance
            if self.config.token:
                kwargs["token"] = self.config.token

            self._service = QiskitRuntimeService(**kwargs)
        return self._service

    def _get_backend_sync(self):
        """Get or create the IBM backend (synchronous).

        Returns:
            IBMBackend instance for the configured backend name.
        """
        if self._backend is None:
            service = self._get_service_sync()
            self._backend = service.backend(self.config.backend_name)
        return self._backend

    async def _get_backend(self):
        """Get or create the IBM backend (async wrapper).

        Returns:
            IBMBackend instance.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._get_backend_sync)

    def _transpile_sync(self, qiskit_circuit, backend):
        """Transpile a circuit for the target backend (synchronous).

        Args:
            qiskit_circuit: Qiskit QuantumCircuit to transpile.
            backend: Target IBM backend.

        Returns:
            Transpiled QuantumCircuit.
        """
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        pm = generate_preset_pass_manager(
            optimization_level=self.config.optimization_level,
            backend=backend,
        )
        return pm.run(qiskit_circuit)

    def _submit_sampler_sync(self, transpiled_circuit, backend, shots: int) -> Any:
        """Run the SamplerV2 primitive (synchronous).

        Args:
            transpiled_circuit: Transpiled circuit ready for execution.
            backend: Target IBM backend.
            shots: Number of measurement shots.

        Returns:
            Submitted SamplerV2 job.
        """
        from qiskit_ibm_runtime import SamplerV2

        sampler = SamplerV2(mode=backend)
        job = sampler.run([transpiled_circuit], shots=shots)
        self._current_job_id = job.job_id()
        return job

    @staticmethod
    def _extract_counts(result) -> dict[str, int]:
        """Extract measurement counts from a SamplerV2 result.

        Thin wrapper over the shared implementation, which MarqovDevice.run
        calls as well: one extraction, so bit order and the multi-register
        guard cannot diverge between the two paths (marqov-sdk#161).

        Args:
            result: SamplerV2 PrimitiveResult.

        Returns:
            Dictionary mapping bitstrings to counts.
        """
        return extract_sampler_counts(result)

    async def execute(
        self,
        circuit: Circuit,
        shots: int = 1000,
        **kwargs: Any,
    ) -> ExecutionResult:
        """Execute a circuit on an IBM Quantum backend.

        Args:
            circuit: The quantum circuit to execute.
            shots: Number of measurement shots.
            **kwargs: Unsupported; any option raises TypeError.

        Returns:
            ExecutionResult with measurement counts and metadata.

        Raises:
            TypeError: If any keyword option is supplied.
            IBMExecutionError: Result retrieval failed or timed out after
                submission; includes the job ID. A timeout does not cancel the
                provider job.
            NotImplementedError: The resolved result has multiple classical
                registers; the message names the job ID.
            ValueError: The resolved result carries no measurement data, or its
                shot total differs from ``shots``; the message names the job ID.
            asyncio.CancelledError: Re-raised when the caller cancels, with
                ``remote_job`` attached. Cancelled while waiting, it names this
                call's job ID (``submission_status`` "submitted") and the
                provider job is not cancelled. Cancelled during submission,
                ``job_id`` is None and ``submission_status`` is "unknown".
            Exception: Pre-submission provider/availability failures propagate.
                A failure raised by the submission itself keeps its type and
                carries ``remote_job`` (``job_id`` None, ``submission_status``
                "unknown") with a do-not-replay note.
        """
        if kwargs:
            raise TypeError("Unsupported IBM execution options")
        if isinstance(shots, bool) or not isinstance(shots, numbers.Integral) or shots <= 0:
            raise ValueError("shots must be a positive integer")
        shots = int(shots)
        circuit = self._validate_circuit(circuit)

        loop = asyncio.get_running_loop()
        start_time = time.perf_counter()

        # Get backend (lazy initialization)
        backend = await self._get_backend()

        # Convert to Qiskit and add measurements if needed
        qiskit_circuit = circuit.to_qiskit()
        if not qiskit_circuit.cregs:
            qiskit_circuit.measure_all()

        # Transpile for target backend
        transpiled = await loop.run_in_executor(
            None,
            partial(self._transpile_sync, qiskit_circuit, backend),
        )

        # Capture this invocation's submitted job before waiting. A timeout does
        # not imply cancellation, and concurrent calls cannot overwrite its ID.
        identity: dict[str, Any] = {
            "provider": "IBM Quantum",
            "backend_name": self.config.backend_name,
            "job_id": None,
            "submission_status": "unknown",
        }
        # A per-execution pool, not the default executor: asyncio.run() joins
        # the default executor on exit, which would hold the caller until the
        # submission or job finishes. No cancel callable: a timeout never
        # cancels the job.
        with BlockingCalls() as calls:
            try:
                job = await calls.call(self._submit_sampler_sync, transpiled, backend, shots)
            except (Exception, asyncio.CancelledError) as exc:
                exc.remote_job = dict(identity)  # type: ignore[attr-defined]
                exc.add_note(
                    "IBM submission acceptance is unknown; the job may still be "
                    "submitted. Do not replay automatically."
                )
                raise
            job_id = job.job_id()
            identity["job_id"] = job_id
            identity["submission_status"] = "submitted"
            try:
                result_call = calls.call(job.result)
                result = (
                    await asyncio.wait_for(result_call, self.config.timeout_seconds)
                    if self.config.timeout_seconds is not None
                    else await result_call
                )
            except asyncio.CancelledError as exc:
                exc.remote_job = dict(identity)  # type: ignore[attr-defined]
                exc.add_note(
                    f"IBM job {job_id!r} was submitted; cancelling the wait does not "
                    "cancel the provider job, which may still be running."
                )
                raise
            except Exception as exc:
                raise IBMExecutionError(job_id) from exc

        # The result resolved; a refusal here is the SDK's, not a retrieval
        # failure, so it keeps its own type rather than IBMExecutionError.
        try:
            counts = self._extract_counts(result)
        except (ValueError, NotImplementedError) as exc:
            raise type(exc)(f"IBM job {job_id}: {exc}") from exc
        except Exception as exc:
            exc.add_note(
                f"IBM job {job_id!r}: the resolved result could not be decoded; "
                "the job is retained"
            )
            raise
        if sum(counts.values()) != shots:
            raise ValueError(
                f"IBM job {job_id}: result shot accounting differs from the submission"
            )

        wall_time = time.perf_counter() - start_time

        from qiskit import qpy

        encoded = io.BytesIO()
        qpy.dump(transpiled, encoded)
        local = type(backend).__module__.startswith(
            ("qiskit_aer.", "qiskit_ibm_runtime.fake_provider.")
        )
        return ExecutionResult(
            counts=counts,
            backend=self.config.backend_name,
            execution_time_ms=wall_time * 1000,
            shots=shots,
            raw_result=result,
            metadata={
                "job_id": job_id,
                "vendor": "IBM",
                "framework": "Qiskit Runtime",
                "engine": "SamplerV2",
                "access_path": "local" if local else "direct",
                "compute_provider": "local" if local else "IBM Quantum",
                "reproducibility": {
                    "record_version": 1,
                    "packages": {p: version(p) for p in ("qiskit", "qiskit-ibm-runtime", "numpy")},
                    "shots": shots,
                    "transpiled_qpy_sha256": hashlib.sha256(encoded.getvalue()).hexdigest(),
                    "counts_sha256": hashlib.sha256(
                        json.dumps(counts, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "bit_order": "qubit_0_first",
                },
                "backend_name": self.config.backend_name,
                "channel": self.config.channel,
                "instance": self.config.instance,
                "optimization_level": self.config.optimization_level,
                "resilience_level": self.config.resilience_level,
                "transpiled_depth": transpiled.depth(),
                "transpiled_gate_count": transpiled.size(),
                "wall_time_ms": wall_time * 1000,
            },
        )

    async def cancel(self, job_id: str) -> bool:
        """Cancel a running IBM Quantum job.

        Args:
            job_id: The job ID to cancel.

        Returns:
            True if cancellation was successful, False otherwise.
        """
        try:
            loop = asyncio.get_running_loop()
            service = await loop.run_in_executor(None, self._get_service_sync)
            job = service.job(job_id)
            await loop.run_in_executor(None, job.cancel)
            return True
        except Exception:  # noqa: BLE001 - cancel() reports failure as False
            return False

    async def get_status(self) -> DeviceStatus:
        """Get live device status from IBM Quantum.

        Maps IBM operational state to standard DeviceStatus.
        Uses pending_jobs for queue depth, estimates ~60s per job.
        """
        try:
            raw = await self.get_backend_status()
            status = "online" if raw.get("operational") else "offline"
            pending = raw.get("pending_jobs")
            queue_time = pending * 60 if pending is not None else None
            return DeviceStatus(
                status=status,
                queue_depth=pending,
                queue_time_seconds=queue_time,
            )
        except Exception:  # noqa: BLE001 - an unreadable status maps to maintenance
            return DeviceStatus(status="maintenance", queue_depth=None, queue_time_seconds=None)

    async def get_backend_status(self) -> dict[str, Any]:
        """Get current backend status.

        Returns:
            Dictionary with status info including operational state
            and pending jobs.
        """
        backend = await self._get_backend()
        loop = asyncio.get_running_loop()
        status = await loop.run_in_executor(None, backend.status)
        return {
            "operational": status.operational,
            "pending_jobs": status.pending_jobs,
            "status_msg": status.status_msg,
        }

    async def is_device_available(self) -> bool:
        """Check if backend is available for execution.

        Returns:
            True if backend is operational, False otherwise.
        """
        status = await self.get_backend_status()
        return status.get("operational", False)
