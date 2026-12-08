"""Tests for marqov.executors module."""

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from marqov.circuits import Circuit, bell_state
from marqov.executors import (
    AzureQuantumExecutor,
    BraketExecutor,
    ExecutionResult,
    ExecutorFactory,
    IBMExecutor,
    IonQExecutor,
    LocalExecutor,
    QuantinuumExecutor,
)
from marqov.executors.azure import AzureQuantumExecutorConfig
from marqov.executors.braket import BraketExecutorConfig, _extract_region_from_arn
from marqov.executors.ibm import IBMExecutorConfig
from marqov.executors.local import LocalExecutorConfig
from marqov.executors.quantinuum import QuantinuumExecutorConfig


class TestExecutionResult:
    """Tests for ExecutionResult dataclass."""

    def test_probabilities(self) -> None:
        """Probabilities are calculated correctly from counts."""
        result = ExecutionResult(
            counts={"00": 500, "11": 500},
            backend="test",
            execution_time_ms=10.0,
            shots=1000,
        )
        probs = result.probabilities
        assert probs["00"] == 0.5
        assert probs["11"] == 0.5

    def test_probabilities_empty(self) -> None:
        """Empty counts return empty probabilities."""
        result = ExecutionResult(
            counts={},
            backend="test",
            execution_time_ms=0.0,
        )
        assert result.probabilities == {}

    def test_metadata_default(self) -> None:
        """Metadata defaults to empty dict."""
        result = ExecutionResult(
            counts={"0": 1},
            backend="test",
            execution_time_ms=0.0,
        )
        assert result.metadata == {}


class TestLocalExecutor:
    """Tests for LocalExecutor."""

    @pytest.mark.asyncio
    async def test_execute_returns_result(self) -> None:
        """Execute returns an ExecutionResult."""
        executor = LocalExecutor()
        circuit = Circuit().h(0)
        result = await executor.execute(circuit, shots=100)

        assert isinstance(result, ExecutionResult)
        assert result.backend == "local"
        assert result.shots == 100

    @pytest.mark.asyncio
    async def test_execute_bell_state(self) -> None:
        """Bell state produces expected measurement distribution."""
        executor = LocalExecutor(LocalExecutorConfig(seed=42))
        circuit = bell_state()
        result = await executor.execute(circuit, shots=1000)

        # Should only have 00 and 11 outcomes
        assert set(result.counts.keys()).issubset({"00", "11"})

        # Total counts should equal shots
        assert sum(result.counts.values()) == 1000

        # Each outcome should be roughly 50% (with some variance)
        for count in result.counts.values():
            assert 400 < count < 600

    @pytest.mark.asyncio
    async def test_execute_reproducible_with_seed(self) -> None:
        """Same seed produces same results."""
        circuit = bell_state()

        executor1 = LocalExecutor(LocalExecutorConfig(seed=123))
        result1 = await executor1.execute(circuit, shots=100)

        executor2 = LocalExecutor(LocalExecutorConfig(seed=123))
        result2 = await executor2.execute(circuit, shots=100)

        assert result1.counts == result2.counts

    @pytest.mark.asyncio
    async def test_execute_metadata(self) -> None:
        """Execution includes simulator metadata."""
        executor = LocalExecutor()
        circuit = Circuit().x(0)
        result = await executor.execute(circuit, shots=10)

        assert "simulator" in result.metadata
        assert result.metadata["simulator"] == "quantumflow"

    @pytest.mark.asyncio
    async def test_execute_records_seed_for_replay(self) -> None:
        """The reproducibility record carries the seed, and replaying it reproduces counts."""
        result = await LocalExecutor(LocalExecutorConfig(seed=123)).execute(bell_state(), shots=100)

        record = result.metadata["reproducibility"]
        assert record["record_version"] == 1
        assert record["seed"] == 123
        assert record["shots"] == 100 == sum(result.counts.values())
        assert record["bit_order"] == "qubit_0_first"
        assert set(record["packages"]) == {"marqov-quantumflow", "numpy"}
        expected = hashlib.sha256(
            json.dumps(result.counts, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert record["counts_sha256"] == expected

        replay = await LocalExecutor(LocalExecutorConfig(seed=record["seed"])).execute(
            bell_state(), shots=100
        )
        assert replay.counts == result.counts

    @pytest.mark.asyncio
    @pytest.mark.parametrize("circuit", [Circuit(), Circuit(num_qubits=0)])
    async def test_zero_width_circuit_is_refused(self, circuit: Circuit) -> None:
        """A circuit with no qubits is refused, not sampled as a one-qubit '0'."""
        with pytest.raises(ValueError, match="no qubits"):
            await LocalExecutor().execute(circuit, shots=10)

    @pytest.mark.asyncio
    async def test_declared_width_without_gates_keys_every_qubit(self) -> None:
        """A declared width with no gates still samples its identity wires."""
        result = await LocalExecutor().execute(Circuit(num_qubits=3), shots=10)

        assert result.counts == {"000": 10}

    @pytest.mark.asyncio
    async def test_execute_records_none_seed_when_unseeded(self) -> None:
        """An unseeded executor records seed None rather than omitting it."""
        result = await LocalExecutor().execute(Circuit().x(0), shots=10)

        assert result.metadata["reproducibility"]["seed"] is None
        assert result.metadata["simulator"] == "quantumflow"

    @pytest.mark.asyncio
    async def test_package_versions_looked_up_once_per_process(self) -> None:
        """Package versions are read from distribution metadata once, not per execute."""
        from importlib.metadata import version as real_version

        import marqov.executors.local as local_module

        calls: list[str] = []

        def counting_version(name: str) -> str:
            calls.append(name)
            return real_version(name)

        local_module._package_versions.cache_clear()
        try:
            with patch("marqov.executors.local.version", counting_version):
                executor = LocalExecutor(LocalExecutorConfig(seed=7))
                for _ in range(3):
                    await executor.execute(bell_state(), shots=10)
        finally:
            local_module._package_versions.cache_clear()

        assert sorted(calls) == ["marqov-quantumflow", "numpy"]

    @pytest.mark.asyncio
    async def test_missing_package_metadata_records_none(self) -> None:
        """Absent distribution metadata records None instead of failing execute."""
        from importlib.metadata import PackageNotFoundError

        import marqov.executors.local as local_module

        def missing_version(name: str) -> str:
            raise PackageNotFoundError(name)

        local_module._package_versions.cache_clear()
        try:
            with patch("marqov.executors.local.version", missing_version):
                result = await LocalExecutor(LocalExecutorConfig(seed=7)).execute(
                    bell_state(), shots=10
                )
        finally:
            local_module._package_versions.cache_clear()

        assert sum(result.counts.values()) == 10
        assert result.metadata["reproducibility"]["packages"] == {
            "marqov-quantumflow": None,
            "numpy": None,
        }

    @pytest.mark.asyncio
    async def test_package_versions_dict_is_fresh_per_result(self) -> None:
        """Each result gets its own packages dict, so mutating one cannot affect another."""
        executor = LocalExecutor()
        first = await executor.execute(bell_state(), shots=10)
        second = await executor.execute(bell_state(), shots=10)

        first_packages = first.metadata["reproducibility"]["packages"]
        second_packages = second.metadata["reproducibility"]["packages"]
        assert first_packages is not second_packages
        first_packages["numpy"] = "mutated"
        assert second_packages["numpy"] != "mutated"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("shots", [-5, 0, 2.5, True, "100", None])
    async def test_invalid_shots_rejected(self, shots: Any) -> None:
        """Non-positive or non-integer shots raise a Marqov error, not numpy's or empty counts."""
        with pytest.raises(ValueError, match="shots must be a positive integer"):
            await LocalExecutor().execute(bell_state(), shots=shots)

    @pytest.mark.asyncio
    async def test_numpy_integer_shots_accepted(self) -> None:
        import numpy as np

        result = await LocalExecutor(LocalExecutorConfig(seed=1)).execute(bell_state(), shots=np.int64(10))
        assert sum(result.counts.values()) == 10
        assert type(result.shots) is int
        assert type(result.metadata["reproducibility"]["shots"]) is int

    @pytest.mark.asyncio
    async def test_execute_timing(self) -> None:
        """Execution time is recorded."""
        executor = LocalExecutor()
        circuit = Circuit().h(0).cnot(0, 1)
        result = await executor.execute(circuit, shots=100)

        assert result.execution_time_ms > 0

    def test_executor_name(self) -> None:
        """Executor name property works."""
        executor = LocalExecutor()
        assert executor.name == "LocalExecutor"

    @pytest.mark.asyncio
    async def test_cancel_returns_false(self) -> None:
        """Cancel returns False (not implemented for local)."""
        executor = LocalExecutor()
        assert await executor.cancel("any-id") is False


class TestBraketExecutorConfig:
    """Tests for BraketExecutorConfig."""

    def test_config_required_fields(self) -> None:
        """Config requires device_arn and s3_bucket."""
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
            s3_bucket="my-bucket",
        )
        assert config.device_arn == "arn:aws:braket:::device/quantum-simulator/amazon/sv1"
        assert config.s3_bucket == "my-bucket"

    def test_config_defaults(self) -> None:
        """Config has sensible defaults."""
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
            s3_bucket="my-bucket",
        )
        assert config.s3_prefix == "marqov"
        assert config.aws_profile is None
        assert config.aws_region is None
        assert config.poll_interval_seconds == 1.0
        assert config.timeout_seconds is None


class TestRegionExtraction:
    """Tests for ARN region extraction."""

    def test_simulator_arn_returns_us_east_1(self) -> None:
        """Simulator ARNs with empty region default to us-east-1."""
        arn = "arn:aws:braket:::device/quantum-simulator/amazon/sv1"
        assert _extract_region_from_arn(arn) == "us-east-1"

    def test_iqm_arn_returns_eu_north_1(self) -> None:
        """IQM ARN returns eu-north-1."""
        arn = "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet"
        assert _extract_region_from_arn(arn) == "eu-north-1"

    def test_rigetti_arn_returns_us_west_1(self) -> None:
        """Rigetti ARN returns us-west-1."""
        arn = "arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3"
        assert _extract_region_from_arn(arn) == "us-west-1"

    def test_ionq_arn_returns_us_east_1(self) -> None:
        """IonQ ARN returns us-east-1."""
        arn = "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1"
        assert _extract_region_from_arn(arn) == "us-east-1"


class TestBraketExecutor:
    """Tests for BraketExecutor with mocked AWS services."""

    @pytest.fixture
    def mock_braket(self) -> MagicMock:
        """Create mock Braket device and task."""
        mock_result = MagicMock()
        mock_result.measurement_counts = {"00": 500, "11": 500}

        mock_task = MagicMock()
        mock_task.id = "arn:aws:braket:us-east-1:123456789:quantum-task/abc123"
        mock_task.result.return_value = mock_result
        mock_task.metadata.return_value = {"status": "COMPLETED", "shots": 1000}

        mock_device = MagicMock()
        mock_device.name = "SV1"
        mock_device.status = "ONLINE"
        mock_device.run.return_value = mock_task

        return {"device": mock_device, "task": mock_task, "result": mock_result}

    @pytest.mark.asyncio
    async def test_execute_returns_result(self, mock_braket: dict) -> None:
        """Execute returns ExecutionResult with correct structure."""
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
            s3_bucket="my-bucket",
        )

        with (
            patch("marqov.executors.braket.AwsDevice", return_value=mock_braket["device"]),
            patch("marqov.executors.braket.boto3.Session"),
            patch("marqov.executors.braket.AwsSession"),
        ):
            executor = BraketExecutor(config)
            circuit = bell_state()
            result = await executor.execute(circuit, shots=1000)

        assert isinstance(result, ExecutionResult)
        assert result.counts == {"00": 500, "11": 500}
        assert result.shots == 1000
        assert "task_arn" in result.metadata
        assert result.metadata["task_arn"] == mock_braket["task"].id

    @pytest.mark.asyncio
    async def test_execute_uses_correct_s3_destination(self, mock_braket: dict) -> None:
        """Execute passes correct S3 destination to device.run()."""
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
            s3_bucket="test-bucket",
            s3_prefix="test-prefix",
        )

        with (
            patch("marqov.executors.braket.AwsDevice", return_value=mock_braket["device"]),
            patch("marqov.executors.braket.boto3.Session"),
            patch("marqov.executors.braket.AwsSession"),
        ):
            executor = BraketExecutor(config)
            circuit = Circuit().h(0)
            await executor.execute(circuit, shots=100)

        # Verify device.run was called with correct S3 destination
        mock_braket["device"].run.assert_called_once()
        call_args = mock_braket["device"].run.call_args
        assert call_args.kwargs["s3_destination_folder"] == ("test-bucket", "test-prefix")

    @pytest.mark.asyncio
    async def test_executor_name(self) -> None:
        """Executor name property works."""
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
            s3_bucket="my-bucket",
        )
        executor = BraketExecutor(config)
        assert executor.name == "BraketExecutor"

    @pytest.mark.asyncio
    async def test_is_device_available(self, mock_braket: dict) -> None:
        """is_device_available returns True when device is ONLINE."""
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
            s3_bucket="my-bucket",
        )

        with (
            patch("marqov.executors.braket.AwsDevice", return_value=mock_braket["device"]),
            patch("marqov.executors.braket.boto3.Session"),
            patch("marqov.executors.braket.AwsSession"),
        ):
            executor = BraketExecutor(config)
            assert await executor.is_device_available() is True

    @pytest.mark.asyncio
    async def test_cancel_returns_true_on_success(self, mock_braket: dict) -> None:
        """Cancel returns True when cancellation succeeds."""
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
            s3_bucket="my-bucket",
        )

        mock_session = MagicMock()
        mock_session.braket_client.cancel_quantum_task.return_value = {}

        with (
            patch("marqov.executors.braket.boto3.Session"),
            patch("marqov.executors.braket.AwsSession", return_value=mock_session),
        ):
            executor = BraketExecutor(config)
            result = await executor.cancel("arn:aws:braket:us-east-1:123:quantum-task/xyz")

        assert result is True

    @pytest.mark.asyncio
    async def test_cancel_returns_false_on_error(self) -> None:
        """Cancel returns False when cancellation fails."""
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
            s3_bucket="my-bucket",
        )

        mock_session = MagicMock()
        mock_session.braket_client.cancel_quantum_task.side_effect = Exception("Task not found")

        with (
            patch("marqov.executors.braket.boto3.Session"),
            patch("marqov.executors.braket.AwsSession", return_value=mock_session),
        ):
            executor = BraketExecutor(config)
            result = await executor.cancel("invalid-arn")

        assert result is False

    @pytest.mark.asyncio
    async def test_verbatim_mode_calls_add_verbatim_box(self, mock_braket: dict) -> None:
        """verbatim=True calls add_verbatim_box() before submitting to the device.

        This is the load-bearing regression test for the SRB verbatim bug:
        without add_verbatim_box(), Rigetti's compiler silently optimises Clifford
        sequences to identity and survival ≈ 1.0 at all sequence lengths.
        """
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q",
            s3_bucket="my-bucket",
        )

        # Track whether add_verbatim_box was called and what was passed to device.run.
        verbatim_wrapper = MagicMock()
        verbatim_wrapper.add_verbatim_box.return_value = MagicMock(name="wrapped_circuit")

        with (
            patch("marqov.executors.braket.AwsDevice", return_value=mock_braket["device"]),
            patch("marqov.executors.braket.boto3.Session"),
            patch("marqov.executors.braket.AwsSession"),
            patch("marqov.executors.braket.BraketCircuit", return_value=verbatim_wrapper),
        ):
            executor = BraketExecutor(config)
            circuit = Circuit().rx(0.5, 0)
            await executor.execute(circuit, shots=100, verbatim=True)

        verbatim_wrapper.add_verbatim_box.assert_called_once()
        submitted = mock_braket["device"].run.call_args.args[0]
        assert submitted is verbatim_wrapper.add_verbatim_box.return_value, (
            "device.run() should receive the verbatim-wrapped circuit, not the raw circuit"
        )

    @pytest.mark.asyncio
    async def test_verbatim_mode_rejects_non_native_gates(self, mock_braket: dict) -> None:
        """verbatim=True raises ValueError if circuit contains non-native gates.

        Catches the case where verbatim=True is passed but the circuit was built
        with clifford_to_circuit() (H/S gates) instead of clifford_to_circuit_native().
        Without this guard, the circuit reaches Rigetti and silently misbehaves.
        """
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q",
            s3_bucket="my-bucket",
        )

        # Construct a mock braket circuit whose instructions contain a non-native gate.
        mock_instr = MagicMock()
        mock_instr.operator.name = "H"
        mock_braket_circuit = MagicMock()
        mock_braket_circuit.instructions = [mock_instr]

        with (
            patch("marqov.executors.braket.AwsDevice", return_value=mock_braket["device"]),
            patch("marqov.executors.braket.boto3.Session"),
            patch("marqov.executors.braket.AwsSession"),
        ):
            executor = BraketExecutor(config)
            circuit = Circuit().h(0)
            with (
                patch.object(circuit, "to_braket", return_value=mock_braket_circuit),
                pytest.raises(ValueError, match="non-native gates"),
            ):
                await executor.execute(circuit, shots=100, verbatim=True)

    @pytest.mark.asyncio
    async def test_verbatim_mode_rejects_explicit_measure(self, mock_braket: dict) -> None:
        """verbatim=True raises OUR ValueError for an explicit Measure instruction.

        Braket refuses to box a subcircuit containing a measurement — `add_verbatim_box`
        raises `ValueError: cannot measure a subcircuit inside a verbatim box.`
        (braket/circuits/circuit.py). So Measure must NOT be in our allowed set: if it
        is, the caller clears our validator and then hits Braket's opaque error instead
        of our actionable one. Braket applies measurement implicitly via `shots`, so an
        explicit Measure is never needed for SRB anyway.
        """
        config = BraketExecutorConfig(
            device_arn="arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q",
            s3_bucket="my-bucket",
        )

        # Native 1Q/2Q gates plus an explicit Measure — previously allow-listed.
        names = ["Rx", "Rz", "CZ", "Measure"]
        mock_instrs = []
        for name in names:
            instr = MagicMock()
            instr.operator.name = name
            mock_instrs.append(instr)
        mock_braket_circuit = MagicMock()
        mock_braket_circuit.instructions = mock_instrs

        with (
            patch("marqov.executors.braket.AwsDevice", return_value=mock_braket["device"]),
            patch("marqov.executors.braket.boto3.Session"),
            patch("marqov.executors.braket.AwsSession"),
        ):
            executor = BraketExecutor(config)
            circuit = Circuit().rx(0.5, 0)
            with (
                patch.object(circuit, "to_braket", return_value=mock_braket_circuit),
                pytest.raises(ValueError, match="non-native gates") as exc,
            ):
                await executor.execute(circuit, shots=100, verbatim=True)
        assert "Measure" in str(exc.value), (
            "the error should name Measure as the offending instruction"
        )


class _FakeQuantinuumResult:
    """Stand-in for pytket's BackendResult, exposing only get_counts()."""

    def __init__(self, counts: dict[tuple[int, ...], int]) -> None:
        self._counts = counts

    def get_counts(self) -> dict[tuple[int, ...], int]:
        return self._counts


class _FakeQuantinuumBackend:
    """Provider-shaped stand-in for pytket's QuantinuumBackend.

    Records the circuit it is handed and derives its counts from that
    circuit's actual measurement map, so a submission carrying no classical
    bits reports an empty-width key instead of being masked by a hardcoded
    counts dict. ``qubit_state`` gives the deterministic outcome of each
    Marqov qubit index; each one is placed in whichever classical bit the
    submitted circuit measures it into, so a reversed measurement map shows
    up as a reversed counts key.
    """

    def __init__(self, qubit_state: dict[int, int]) -> None:
        self.qubit_state = qubit_state
        self.submitted: Any = None
        self.shots: int | None = None
        self.optimisation_level: int | None = None

    def get_compiled_circuit(self, circuit: Any, optimisation_level: int = 2) -> Any:
        self.optimisation_level = optimisation_level
        return circuit

    def process_circuit(self, circuit: Any, n_shots: int, **kwargs: Any) -> tuple[str, ...]:
        self.submitted = circuit
        self.shots = n_shots
        return ("fake-job-id",)

    @staticmethod
    def get_jobid(handle: tuple[str, ...]) -> str:
        return handle[0]

    def get_result(self, handle: tuple[str, ...], **kwargs: Any) -> _FakeQuantinuumResult:
        outcome = [0] * self.submitted.n_bits
        for qubit, bit_index in self.submitted.qubit_readout.items():
            outcome[bit_index] = self.qubit_state[qubit.index[0]]
        assert self.shots is not None
        return _FakeQuantinuumResult({tuple(outcome): self.shots})


class TestQuantinuumExecutor:
    """Tests for QuantinuumExecutor."""

    def test_config_validation(self) -> None:
        """Config validates required fields."""
        config = QuantinuumExecutorConfig(
            device_name="H2-1",
            simulator="state-vector",
            group="test-group",
            label="test-label",
        )
        assert config.device_name == "H2-1"
        assert config.simulator == "state-vector"
        assert config.group == "test-group"
        assert config.label == "test-label"
        assert config.provider is None
        assert config.api_handler is None
        assert config.compilation_config is None
        assert config.options == {}
        assert config.poll_interval_seconds == 2.0
        assert config.timeout_seconds == 300.0
        assert config.optimisation_level == 2



    def test_executor_creation(self) -> None:
        """Executor can be created with valid config."""
        config = QuantinuumExecutorConfig(
            device_name="H2-1",
            simulator="state-vector",
            group="test-group",
            label="test-label",
        )
        executor = QuantinuumExecutor(config)
        assert executor.config == config
        assert executor.name == "QuantinuumExecutor"


    def test_pytket_counts_tuple_keys(self) -> None:
        raw = {(0, 0): 512, (1, 1): 488}
        assert QuantinuumExecutor._pytket_counts_to_bitstring(raw) == {"00": 512, "11": 488}
   
    def test_pytket_counts_string_keys_passthrough(self) -> None:
        raw = {"00": 300, "11": 700}
        assert QuantinuumExecutor._pytket_counts_to_bitstring(raw) == {"00": 300, "11": 700}

    @pytest.mark.asyncio
    async def test_execute_submits_a_measured_circuit(self) -> None:
        """execute() measures the converted circuit before submitting it."""
        pytest.importorskip("pytket")

        circuit = bell_state()
        backend = _FakeQuantinuumBackend({0: 0, 1: 0})
        executor = QuantinuumExecutor(
            QuantinuumExecutorConfig(device_name="H2-1", simulator="state-vector")
        )

        with patch.object(
            executor, "_get_backend", new_callable=AsyncMock, return_value=backend
        ):
            result = await executor.execute(circuit, shots=1000)

        assert backend.submitted is not None
        assert backend.submitted.n_qubits == circuit.num_qubits
        assert backend.submitted.n_bits == backend.submitted.n_qubits, (
            "the submitted circuit must carry one classical bit per qubit"
        )
        assert result.counts
        for key in result.counts:
            assert len(key) == circuit.num_qubits, (
                f"counts key {key!r} is not {circuit.num_qubits} bits wide"
            )

    @pytest.mark.asyncio
    async def test_execute_preserves_qubit_zero_leftmost_order(self) -> None:
        """An asymmetric circuit reads back with qubit 0 as the leftmost bit."""
        pytest.importorskip("pytket")

        # X on qubit 0 of two qubits; the Z on qubit 1 only widens the circuit.
        circuit = Circuit().x(0).z(1)
        backend = _FakeQuantinuumBackend({0: 1, 1: 0})
        executor = QuantinuumExecutor(
            QuantinuumExecutorConfig(device_name="H2-1", simulator="state-vector")
        )

        with patch.object(
            executor, "_get_backend", new_callable=AsyncMock, return_value=backend
        ):
            result = await executor.execute(circuit, shots=500)

        assert result.counts == {"10": 500}

    @pytest.mark.asyncio
    async def test_execute_does_not_double_measure(self) -> None:
        """A circuit that already carries measurements is submitted unchanged."""
        pytest.importorskip("pytket")
        from pytket import Circuit as TketCircuit
        from pytket.circuit import OpType

        circuit = bell_state()
        premeasured = TketCircuit(circuit.num_qubits)
        premeasured.H(0)
        premeasured.CX(0, 1)
        premeasured.measure_all()
        backend = _FakeQuantinuumBackend({0: 0, 1: 0})
        executor = QuantinuumExecutor(
            QuantinuumExecutorConfig(device_name="H2-1", simulator="state-vector")
        )

        with patch.object(
            executor, "_get_backend", new_callable=AsyncMock, return_value=backend
        ), patch.object(Circuit, "to_pytket", return_value=premeasured):
            result = await executor.execute(circuit, shots=100)

        assert backend.submitted.n_bits == circuit.num_qubits
        # Exactly one measurement per qubit: a second measure_all() would add more.
        assert backend.submitted.n_gates_of_type(OpType.Measure) == circuit.num_qubits
        assert result.counts == {"00": 100}

    @pytest.mark.asyncio
    async def test_execute_converts_tuple_counts(self) -> None:
        """execute() converts pytket tuple counts to bitstring ExecutionResult.counts."""
        mock_result = MagicMock()
        mock_result.get_counts.return_value = {(0, 0): 512, (1, 1): 488}

        config = QuantinuumExecutorConfig(
            device_name="H2-1",
            simulator="state-vector",
            group="test-group",
            label="test-label",
        )
        executor = QuantinuumExecutor(config)

        with (
            patch.object(executor, "_get_backend", new_callable=AsyncMock, return_value=MagicMock()),
            patch.object(executor, "_run_sync", return_value=(mock_result, "job-123")),
            patch.object(Circuit, "to_pytket", return_value=MagicMock()),
        ):
            result = await executor.execute(bell_state(), shots=1000)

        assert isinstance(result, ExecutionResult)
        assert result.counts == {"00": 512, "11": 488}
        assert result.shots == 1000
        assert result.metadata["job_id"] == "job-123"

class TestAzureQuantumExecutor:
    """Tests for AzureQuantumExecutor."""

    def test_config_validation(self) -> None:
        """Config validates framework parameter."""
        # Valid frameworks
        config1 = AzureQuantumExecutorConfig(
            subscription_id="test",
            resource_group="test-rg",
            workspace_name="test-ws",
            location="eastus",
            target="ionq.simulator",
            framework="qiskit",
        )
        assert config1.framework == "qiskit"

        config2 = AzureQuantumExecutorConfig(
            subscription_id="test",
            resource_group="test-rg",
            workspace_name="test-ws",
            location="eastus",
            target="ionq.simulator",
            framework="cirq",
        )
        assert config2.framework == "cirq"

        # Invalid framework should raise
        with pytest.raises(ValueError, match="Unsupported framework"):
            AzureQuantumExecutorConfig(
                subscription_id="test",
                resource_group="test-rg",
                workspace_name="test-ws",
                location="eastus",
                target="ionq.simulator",
                framework="invalid",
            )

    def test_executor_creation(self) -> None:
        """Executor can be created with valid config."""
        config = AzureQuantumExecutorConfig(
            subscription_id="test-subscription",
            resource_group="quantum-rg",
            workspace_name="my-workspace",
            location="eastus",
            target="ionq.simulator",
            framework="qiskit",
        )
        executor = AzureQuantumExecutor(config)
        assert executor.config == config
        assert executor.name == "AzureQuantumExecutor"

    # Note: Integration tests requiring real Azure credentials
    # should be marked with @pytest.mark.integration and run separately
    # Example:
    # @pytest.mark.integration
    # @pytest.mark.asyncio
    # async def test_execute_ionq_simulator(self) -> None:
    #     """Execute on Azure IonQ simulator (requires Azure credentials)."""
    #     config = AzureQuantumExecutorConfig(
    #         subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID"),
    #         resource_group=os.getenv("AZURE_RESOURCE_GROUP"),
    #         workspace_name=os.getenv("AZURE_WORKSPACE_NAME"),
    #         location=os.getenv("AZURE_LOCATION", "eastus"),
    #         target="ionq.simulator",
    #         framework="qiskit",
    #     )
    #     executor = AzureQuantumExecutor(config)
    #     circuit = bell_state()
    #     result = await executor.execute(circuit, shots=100)
    #     assert "00" in result.counts or "11" in result.counts
    #     assert result.shots == 100


class TestSmartCircuitErrors:
    """Tests for framework-aware error messages on executors."""

    def _make_mock(self, module: str, qualname: str):
        """Create a mock object whose type reports the given module and qualname."""
        cls = type(qualname, (), {"__module__": module, "__qualname__": qualname})
        return cls()

    @pytest.mark.asyncio
    async def test_qiskit_circuit_gives_conversion_hint(self) -> None:
        """Passing a Qiskit-like object gives a specific conversion hint."""
        executor = LocalExecutor()
        fake_qc = self._make_mock("qiskit.circuit", "QuantumCircuit")

        with pytest.raises(TypeError, match="Circuit.from_qiskit") as exc_info:
            await executor.execute(fake_qc)
        assert "marqov[qiskit]" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_cirq_circuit_gives_conversion_hint(self) -> None:
        """Passing a Cirq-like object gives a specific conversion hint."""
        executor = LocalExecutor()
        fake_cc = self._make_mock("cirq.circuits", "Circuit")

        with pytest.raises(TypeError, match="Circuit.from_cirq") as exc_info:
            await executor.execute(fake_cc)
        assert "marqov[cirq]" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_pennylane_tape_gives_conversion_hint(self) -> None:
        """Passing a PennyLane-like object gives a specific conversion hint."""
        executor = LocalExecutor()
        fake_tape = self._make_mock("pennylane.tape", "QuantumTape")

        with pytest.raises(TypeError, match="Circuit.from_pennylane") as exc_info:
            await executor.execute(fake_tape)
        assert "marqov[pennylane]" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_unknown_type_gives_generic_error(self) -> None:
        """Passing an unrecognized type lists all supported frameworks."""
        executor = LocalExecutor()

        with pytest.raises(TypeError, match="Expected a Marqov Circuit") as exc_info:
            await executor.execute("not a circuit")
        error_msg = str(exc_info.value)
        assert "from_qiskit" in error_msg
        assert "from_cirq" in error_msg
        assert "from_pennylane" in error_msg

    @pytest.mark.asyncio
    async def test_marqov_circuit_passes_through(self) -> None:
        """Marqov Circuit is accepted without error."""
        executor = LocalExecutor()
        circuit = Circuit().h(0)
        result = await executor.execute(circuit, shots=10)
        assert isinstance(result, ExecutionResult)


class TestDeviceStatus:
    """Tests for DeviceStatus dataclass."""

    def test_always_online(self) -> None:
        from marqov.executors.base import DeviceStatus
        status = DeviceStatus.always_online()
        assert status.status == "online"
        assert status.queue_depth == 0
        assert status.queue_time_seconds == 0

    def test_fields(self) -> None:
        from marqov.executors.base import DeviceStatus
        status = DeviceStatus(status="offline", queue_depth=42, queue_time_seconds=1260)
        assert status.status == "offline"
        assert status.queue_depth == 42
        assert status.queue_time_seconds == 1260

    def test_none_queue_fields(self) -> None:
        from marqov.executors.base import DeviceStatus
        status = DeviceStatus(status="maintenance", queue_depth=None, queue_time_seconds=None)
        assert status.queue_depth is None
        assert status.queue_time_seconds is None


class TestBaseExecutorGetStatus:
    """Tests for BaseExecutor.get_status() default."""

    @pytest.mark.asyncio
    async def test_default_returns_always_online(self) -> None:
        executor = LocalExecutor()
        status = await executor.get_status()
        assert status.status == "online"
        assert status.queue_depth == 0
        assert status.queue_time_seconds == 0


class TestBraketExecutorGetStatus:
    """Tests for BraketExecutor.get_status()."""

    @pytest.mark.asyncio
    async def test_online_status(self) -> None:
        config = BraketExecutorConfig(device_arn="arn:aws:braket:::device/qpu/ionq/Aria-1", s3_bucket="unused")
        executor = BraketExecutor(config)
        mock_device = MagicMock()
        mock_device.status = "ONLINE"
        mock_queue = MagicMock()
        mock_queue.quantum_tasks = {"Normal": 5, "Priority": 2}
        mock_device.queue_depth.return_value = mock_queue
        executor._device = mock_device
        status = await executor.get_status()
        assert status.status == "online"
        assert status.queue_depth == 7
        assert status.queue_time_seconds == 210

    @pytest.mark.asyncio
    async def test_offline_status(self) -> None:
        config = BraketExecutorConfig(device_arn="arn:aws:braket:::device/qpu/ionq/Aria-1", s3_bucket="unused")
        executor = BraketExecutor(config)
        mock_device = MagicMock()
        mock_device.status = "OFFLINE"
        executor._device = mock_device
        status = await executor.get_status()
        assert status.status == "offline"

    @pytest.mark.asyncio
    async def test_retired_maps_to_offline(self) -> None:
        config = BraketExecutorConfig(device_arn="arn:aws:braket:::device/qpu/ionq/Aria-1", s3_bucket="unused")
        executor = BraketExecutor(config)
        mock_device = MagicMock()
        mock_device.status = "RETIRED"
        executor._device = mock_device
        status = await executor.get_status()
        assert status.status == "offline"

    @pytest.mark.asyncio
    async def test_unknown_status_maps_to_maintenance(self) -> None:
        config = BraketExecutorConfig(device_arn="arn:aws:braket:::device/qpu/ionq/Aria-1", s3_bucket="unused")
        executor = BraketExecutor(config)
        mock_device = MagicMock()
        mock_device.status = "UNKNOWN_STATUS"
        mock_device.queue_depth.return_value = MagicMock(quantum_tasks=None)
        executor._device = mock_device
        status = await executor.get_status()
        assert status.status == "maintenance"

    @pytest.mark.asyncio
    async def test_queue_depth_failure_returns_none(self) -> None:
        config = BraketExecutorConfig(device_arn="arn:aws:braket:::device/qpu/ionq/Aria-1", s3_bucket="unused")
        executor = BraketExecutor(config)
        mock_device = MagicMock()
        mock_device.status = "ONLINE"
        mock_device.queue_depth.side_effect = Exception("API error")
        executor._device = mock_device
        status = await executor.get_status()
        assert status.status == "online"
        assert status.queue_depth is None
        assert status.queue_time_seconds is None

    @pytest.mark.asyncio
    async def test_device_failure_returns_maintenance(self) -> None:
        config = BraketExecutorConfig(device_arn="arn:aws:braket:::device/qpu/ionq/Aria-1", s3_bucket="unused")
        executor = BraketExecutor(config)
        with patch.object(executor, '_get_device', side_effect=Exception("Connection failed")):
            status = await executor.get_status()
            assert status.status == "maintenance"
            assert status.queue_depth is None

class TestQuantinuumExecutorGetStatus:
    """Tests for QuantinuumExecutor.get_status()."""

    @pytest.mark.asyncio
    async def test_online_status(self) -> None:
        config = QuantinuumExecutorConfig(device_name="H2-1", simulator="state-vector", group="test-group", label="test-label")
        executor = QuantinuumExecutor(config)
        with patch.object(executor, 'get_device_status', new_callable=AsyncMock, return_value="online"):
            status = await executor.get_status()
            assert status.status == "online"
            assert status.queue_depth is None

    @pytest.mark.asyncio
    async def test_offline_status(self) -> None:
        config = QuantinuumExecutorConfig(device_name="H2-1", simulator="state-vector", group="test-group", label="test-label")
        executor = QuantinuumExecutor(config)
        with patch.object(executor, 'get_device_status', new_callable=AsyncMock, return_value="offline"):
            status = await executor.get_status()
            assert status.status == "offline"
            assert status.queue_depth is None
class TestAzureExecutorGetStatus:
    """Tests for AzureQuantumExecutor.get_status()."""

    @pytest.mark.asyncio
    async def test_available_maps_to_online(self) -> None:
        config = AzureQuantumExecutorConfig(
            subscription_id="sub", resource_group="rg",
            workspace_name="ws", location="eastus", target="ionq.simulator",
        )
        executor = AzureQuantumExecutor(config)
        with patch.object(executor, '_read_device_status', new_callable=AsyncMock, return_value="Available"):
            status = await executor.get_status()
            assert status.status == "online"
            assert status.queue_depth is None

    @pytest.mark.asyncio
    async def test_degraded_maps_to_maintenance(self) -> None:
        config = AzureQuantumExecutorConfig(
            subscription_id="sub", resource_group="rg",
            workspace_name="ws", location="eastus", target="ionq.simulator",
        )
        executor = AzureQuantumExecutor(config)
        with patch.object(executor, '_read_device_status', new_callable=AsyncMock, return_value="Degraded"):
            status = await executor.get_status()
            assert status.status == "maintenance"

    @pytest.mark.asyncio
    async def test_unavailable_maps_to_offline(self) -> None:
        config = AzureQuantumExecutorConfig(
            subscription_id="sub", resource_group="rg",
            workspace_name="ws", location="eastus", target="ionq.simulator",
        )
        executor = AzureQuantumExecutor(config)
        with patch.object(executor, '_read_device_status', new_callable=AsyncMock, return_value="Unavailable"):
            status = await executor.get_status()
            assert status.status == "offline"

    @pytest.mark.asyncio
    async def test_error_returns_maintenance(self) -> None:
        config = AzureQuantumExecutorConfig(
            subscription_id="sub", resource_group="rg",
            workspace_name="ws", location="eastus", target="ionq.simulator",
        )
        executor = AzureQuantumExecutor(config)
        with patch.object(executor, '_read_device_status', new_callable=AsyncMock, side_effect=Exception("API error")):
            status = await executor.get_status()
            assert status.status == "maintenance"
            assert status.queue_depth is None


class TestIBMExecutorGetStatus:
    """Tests for IBMExecutor.get_status()."""

    @pytest.mark.asyncio
    async def test_operational_maps_to_online(self) -> None:
        """IBM operational=True maps to 'online' with queue depth."""
        config = IBMExecutorConfig(backend_name="ibm_kingston")
        executor = IBMExecutor(config)
        with patch.object(executor, 'get_backend_status', new_callable=AsyncMock,
                          return_value={"operational": True, "pending_jobs": 5, "status_msg": "active"}):
            status = await executor.get_status()
            assert status.status == "online"
            assert status.queue_depth == 5
            assert status.queue_time_seconds == 300  # 5 * 60

    @pytest.mark.asyncio
    async def test_not_operational_maps_to_offline(self) -> None:
        """IBM operational=False maps to 'offline'."""
        config = IBMExecutorConfig(backend_name="ibm_kingston")
        executor = IBMExecutor(config)
        with patch.object(executor, 'get_backend_status', new_callable=AsyncMock,
                          return_value={"operational": False, "pending_jobs": 0, "status_msg": "down"}):
            status = await executor.get_status()
            assert status.status == "offline"
            assert status.queue_depth == 0

    @pytest.mark.asyncio
    async def test_error_returns_maintenance(self) -> None:
        """API failure returns maintenance."""
        config = IBMExecutorConfig(backend_name="ibm_kingston")
        executor = IBMExecutor(config)
        with patch.object(executor, 'get_backend_status', new_callable=AsyncMock,
                          side_effect=Exception("API error")):
            status = await executor.get_status()
            assert status.status == "maintenance"
            assert status.queue_depth is None

    @pytest.mark.asyncio
    async def test_none_pending_jobs(self) -> None:
        """None pending_jobs returns None queue_time."""
        config = IBMExecutorConfig(backend_name="ibm_kingston")
        executor = IBMExecutor(config)
        with patch.object(executor, 'get_backend_status', new_callable=AsyncMock,
                          return_value={"operational": True, "pending_jobs": None, "status_msg": "active"}):
            status = await executor.get_status()
            assert status.status == "online"
            assert status.queue_depth is None
            assert status.queue_time_seconds is None


class TestExecutorFactory:
    """Tests for ExecutorFactory provider routing."""

    def test_ionq_direct_is_supported(self) -> None:
        """IonQ Direct is listed as a supported provider."""
        assert ExecutorFactory.is_provider_supported("IonQ Direct")
        assert "IonQ Direct" in ExecutorFactory.get_supported_providers()

    def test_create_ionq_executor(self) -> None:
        """Factory builds an IonQExecutor for the IonQ Direct provider."""
        executor = ExecutorFactory.create_executor(
            "qpu.aria-1",
            {"provider": "IonQ Direct", "api_key": "test-key"},
        )
        assert isinstance(executor, IonQExecutor)
        assert executor.config.target == "qpu.aria-1"
        assert executor.config.api_key == "test-key"

    def test_create_ionq_executor_uses_explicit_target(self) -> None:
        """An explicit target overrides the backend slug."""
        executor = ExecutorFactory.create_executor(
            "ignored-slug",
            {"provider": "IonQ Direct", "target": "simulator"},
        )
        assert isinstance(executor, IonQExecutor)
        assert executor.config.target == "simulator"

    def test_missing_provider_raises(self) -> None:
        """A config without a provider raises ValueError."""
        with pytest.raises(ValueError, match="missing 'provider'"):
            ExecutorFactory.create_executor("sv1", {})

    @pytest.mark.asyncio
    async def test_local_executor_receives_configured_seed(self) -> None:
        """A seed in the local backend config reaches the executor and its result record."""
        executor = ExecutorFactory.create_executor("local", {"provider": "Local", "seed": 73})
        assert isinstance(executor, LocalExecutor)
        assert executor.config.seed == 73

        result = await executor.execute(bell_state(), shots=100)
        assert result.metadata["reproducibility"]["seed"] == 73
        direct = await LocalExecutor(LocalExecutorConfig(seed=73)).execute(bell_state(), shots=100)
        assert result.counts == direct.counts

    def test_local_executor_without_seed_is_unseeded(self) -> None:
        executor = ExecutorFactory.create_executor("local", {"provider": "Local"})
        assert isinstance(executor, LocalExecutor)
        assert executor.config.seed is None

    def test_local_executor_numpy_integer_seed_accepted_as_int(self) -> None:
        import numpy as np

        executor = ExecutorFactory.create_executor("local", {"provider": "Local", "seed": np.int64(5)})
        assert executor.config.seed == 5 and type(executor.config.seed) is int

    @pytest.mark.parametrize("value", ["73", 7.0, True, -1])
    def test_local_executor_bad_seed_rejected_naming_key(self, value: Any) -> None:
        with pytest.raises(ValueError, match="'seed'"):
            ExecutorFactory.create_executor("local", {"provider": "Local", "seed": value})

    def test_supported_providers_has_no_duplicates(self) -> None:
        """Regression: `IonQ Direct` was listed twice after concurrent unitaryHACK merges
        re-added it. get_supported_providers() must have no duplicates."""
        providers = ExecutorFactory.get_supported_providers()
        assert len(providers) == len(set(providers)), (
            f"duplicate provider(s) in get_supported_providers(): {providers}")

    def test_supported_providers_matches_the_registered_executors(self) -> None:
        """The list must be exactly the providers create_executor() dispatches to, so a new
        executor added without updating the list (or vice versa) trips this. The expected
        set is read from the factory's own ``provider == "<name>"`` branches."""
        import inspect
        import re

        from marqov.executors import factory

        dispatched = set(re.findall(r'provider == "([^"]+)"', inspect.getsource(factory)))
        assert dispatched, "no provider dispatch branches found; update this test's pattern"
        assert set(ExecutorFactory.get_supported_providers()) == dispatched

    def test_alice_bob_is_a_supported_provider(self) -> None:
        """Alice & Bob is dispatched by the factory, so the pre-check must accept it."""
        assert ExecutorFactory.is_provider_supported("Alice & Bob")

    def test_unsupported_provider_error_lists_all_supported_providers(self) -> None:
        """Regression (#85): the error message is built from get_supported_providers() at
        raise time, so it can't silently drop a provider (it previously omitted
        Quantinuum even though the Quantinuum branch was wired up)."""
        with pytest.raises(ValueError, match="Unsupported provider") as exc_info:
            ExecutorFactory.create_executor("nope", {"provider": "Not A Real Provider"})
        message = str(exc_info.value)
        for provider in ExecutorFactory.get_supported_providers():
            assert provider in message, f"{provider!r} missing from error message: {message!r}"


class TestProviderListDocSync:
    """Regression (#85): the provider registry is the single source of truth, but the
    package docstring and README table are hand-written prose that can't be generated
    from it. Pin them here so the next provider added to the registry without updating
    these surfaces fails CI instead of silently diverging."""

    def test_package_docstring_mentions_every_provider(self) -> None:
        """marqov/__init__.py's module docstring must name every supported provider."""
        import marqov

        doc = marqov.__doc__ or ""
        for provider in ExecutorFactory.get_supported_providers():
            assert provider in doc, f"{provider!r} missing from marqov/__init__.py docstring"

    def test_readme_supported_backends_table_mentions_every_provider(self) -> None:
        """README.md's "Supported Backends" table must have a row for every provider."""
        readme_path = Path(__file__).resolve().parent.parent / "README.md"
        readme = readme_path.read_text()

        start = readme.index("## Supported Backends")
        end = readme.index("\n---", start)
        table = readme[start:end]

        for provider in ExecutorFactory.get_supported_providers():
            assert provider in table, f"{provider!r} missing from README Supported Backends table"

    def test_every_readme_backend_row_is_a_supported_provider(self) -> None:
        """Reverse direction (marqov-sdk#139): a README row with no provider behind it must fail.

        Matches on a provider name appearing in the row's first cell, because the
        status cells carry install caveats and the first cells carry parentheticals.
        """
        readme_path = Path(__file__).resolve().parent.parent / "README.md"
        readme = readme_path.read_text()

        start = readme.index("## Supported Backends")
        end = readme.index("\n---", start)
        rows = [
            line for line in readme[start:end].splitlines()
            if line.startswith("|") and not line.startswith("|---") and not line.startswith("| Backend ")
        ]
        assert rows, "no rows parsed from the README Supported Backends table"

        # Row labels that differ from the registry's provider key.
        aliases = {
            "Local (QuantumFlow simulator)": "Local",
            "CESGA CUNQA": "CUNQA",
        }
        providers = ExecutorFactory.get_supported_providers()
        for row in rows:
            first_cell = row.split("|")[1].strip()
            matched = [
                p for p in providers
                if p in first_cell or any(k in first_cell and v == p for k, v in aliases.items())
            ]
            assert matched, f"README row {first_cell!r} has no provider in get_supported_providers()"

    def test_factory_module_docstring_mentions_every_provider(self) -> None:
        """marqov-sdk#139: the factory module docstring enumerates every returned provider."""
        import marqov.executors.factory as factory_module

        doc = factory_module.__doc__ or ""
        for provider in ExecutorFactory.get_supported_providers():
            assert provider in doc, f"{provider!r} missing from factory.py module docstring"

    def test_get_supported_providers_docstring_example_matches_return(self) -> None:
        """marqov-sdk#139: the docstring example is compared to the real return value."""
        import ast

        doc = ExecutorFactory.get_supported_providers.__doc__ or ""
        marker = ">>> ExecutorFactory.get_supported_providers()\n"
        after = doc.split(marker, 1)[1]
        example = ast.literal_eval(after.strip().splitlines()[0].strip())
        assert example == ExecutorFactory.get_supported_providers()


class TestCUNQAFactoryDispatch:
    """marqov-sdk#139: CUNQA is reachable through ExecutorFactory.create_executor."""

    def test_create_executor_carries_config_values_and_defaults(self) -> None:
        from marqov.executors import CUNQAExecutor

        with patch("marqov.executors.cunqa._CunqaModuleClient", MagicMock()):
            executor = ExecutorFactory.create_executor(
                "cunqa",
                {
                    "provider": "CUNQA",
                    "n_qpus": 8,
                    "walltime": "00:30:00",
                    "co_located": False,
                    "mem_per_qpu_gb": 2,
                },
            )
        assert isinstance(executor, CUNQAExecutor)
        cfg = executor._config
        assert (cfg.n_qpus, cfg.walltime, cfg.co_located, cfg.mem_per_qpu_gb) == (
            8, "00:30:00", False, 2,
        )
        # Omitted keys fall back to the dataclass defaults.
        assert (cfg.simulator, cfg.classical_comm, cfg.quantum_comm) == ("Aer", False, False)
        assert (cfg.startup_timeout_s, cfg.poll_interval_s) == (60.0, 1.0)

    def test_provider_is_listed(self) -> None:
        assert "CUNQA" in ExecutorFactory.get_supported_providers()

    def test_importing_factory_does_not_import_cunqa(self) -> None:
        """Method: fresh subprocess; assert the cunqa package is absent from sys.modules."""
        import subprocess
        import sys

        code = (
            "import sys; import marqov.executors.factory; "
            "sys.exit(1 if 'cunqa' in sys.modules else 0)"
        )
        assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


class TestCUNQAFactoryConfigValidation:
    """CUNQA config values are type-checked in the factory, naming the bad key."""

    @pytest.mark.parametrize(
        ("key", "value", "received"),
        [
            ("n_qpus", "4", "str"),
            ("n_qpus", True, "bool"),
            ("n_qpus", 4.0, "float"),
            ("mem_per_qpu_gb", "4", "str"),
            ("startup_timeout_s", "60", "str"),
            ("poll_interval_s", None, "NoneType"),
            ("poll_interval_s", True, "bool"),
            ("co_located", "true", "str"),
            ("classical_comm", 1, "int"),
            ("simulator", 3, "int"),
            ("walltime", 600, "int"),
        ],
    )
    def test_bad_value_raises_naming_key_and_type(self, key: str, value: Any, received: str) -> None:
        with pytest.raises(ValueError) as exc_info:
            ExecutorFactory.create_executor("cunqa", {"provider": "CUNQA", key: value})
        message = str(exc_info.value)
        assert repr(key) in message
        assert received in message

    @pytest.mark.parametrize("dtype", ["int64", "int32"])
    def test_numpy_integer_n_qpus_accepted_like_config(self, dtype: str) -> None:
        import numpy as np

        value = getattr(np, dtype)(4)
        with patch("marqov.executors.cunqa._CunqaModuleClient", MagicMock()):
            executor = ExecutorFactory.create_executor("cunqa", {"provider": "CUNQA", "n_qpus": value})
        assert executor._config.n_qpus == 4 and type(executor._config.n_qpus) is int

    @pytest.mark.parametrize("value", [0, -2])
    def test_non_positive_n_qpus_rejected_naming_key(self, value: int) -> None:
        with pytest.raises(ValueError, match=rf"'n_qpus'.*n_qpus must be >= 1, got {value}"):
            ExecutorFactory.create_executor("cunqa", {"provider": "CUNQA", "n_qpus": value})

    @pytest.mark.parametrize("key", ["startup_timeout_s", "poll_interval_s"])
    @pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
    def test_non_positive_or_non_finite_timing_rejected(self, key: str, value: float) -> None:
        with pytest.raises(ValueError, match=rf"{key} must be"):
            ExecutorFactory.create_executor("cunqa", {"provider": "CUNQA", key: value})

    @pytest.mark.parametrize("key", ["startup_timeout_s", "poll_interval_s"])
    def test_numpy_float32_timing_accepted_like_config(self, key: str) -> None:
        import numpy as np

        with patch("marqov.executors.cunqa._CunqaModuleClient", MagicMock()):
            executor = ExecutorFactory.create_executor(
                "cunqa", {"provider": "CUNQA", key: np.float32(2.5)}
            )
        value = getattr(executor._config, key)
        assert value == 2.5 and type(value) is float

    def test_int_accepted_for_float_fields(self) -> None:
        with patch("marqov.executors.cunqa._CunqaModuleClient", MagicMock()):
            executor = ExecutorFactory.create_executor(
                "cunqa", {"provider": "CUNQA", "startup_timeout_s": 30, "poll_interval_s": 2}
            )
        assert executor._config.startup_timeout_s == 30
        assert executor._config.poll_interval_s == 2

    def test_seed_key_is_rejected_because_it_is_not_applied(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            ExecutorFactory.create_executor("cunqa", {"provider": "CUNQA", "seed": 7})
        assert "'seed'" in str(exc_info.value)
        assert "omit" in str(exc_info.value)


def test_local_executor_config_is_exported_from_the_executors_package():
    """``LocalExecutorConfig`` is importable from ``marqov.executors`` like every other config."""
    from marqov import executors
    from marqov.executors.local import LocalExecutorConfig as defined

    assert executors.LocalExecutorConfig is defined
    assert "LocalExecutorConfig" in executors.__all__
