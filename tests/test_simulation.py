"""Tests for marqov.simulation module."""

from typing import ClassVar
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from marqov.circuits import Circuit, bell_state
from marqov.executors.base import ExecutionResult
from marqov.executors.factory import ExecutorFactory
from marqov.executors.quantinuum import QuantinuumExecutor
from marqov.simulation.backends import SIMULATION_BACKENDS
from marqov.simulation.circuit_converter import convert_counts, count_qubits, ensure_measurements
from marqov.simulation.config import SimulationConfig
from marqov.simulation.executor import (
    SimulationExecutor,
    _import_qristal_core,
    _validate_qubit_limit,
)


class TestCountQubits:
    """Tests for count_qubits function."""

    def test_single_qreg(self) -> None:
        """Parses single qreg declaration."""
        qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\n'
        assert count_qubits(qasm) == 4

    def test_multiple_qregs(self) -> None:
        """Sums across multiple qreg declarations."""
        qasm = 'OPENQASM 2.0;\nqreg a[2];\nqreg b[3];\n'
        assert count_qubits(qasm) == 5

    def test_no_qreg_raises(self) -> None:
        """Raises ValueError when no qreg found."""
        with pytest.raises(ValueError, match="No qreg declaration"):
            count_qubits('OPENQASM 2.0;\n')

    def test_qreg_with_whitespace(self) -> None:
        """Handles varying whitespace in qreg declaration."""
        qasm = 'OPENQASM 2.0;\nqreg   q[10];\n'
        assert count_qubits(qasm) == 10


class TestEnsureMeasurements:
    """Tests for ensure_measurements function."""

    def test_adds_measurements_when_missing(self) -> None:
        """Appends creg + measure instructions to QASM without measurements."""
        qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0],q[1];\n'
        result = ensure_measurements(qasm)
        assert "creg c_q[2];" in result
        assert "measure q[0] -> c_q[0];" in result
        assert "measure q[1] -> c_q[1];" in result

    def test_preserves_existing_measurements(self) -> None:
        """Does not modify QASM that already has measure statements."""
        qasm = 'OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nmeasure q[0] -> c[0];\n'
        assert ensure_measurements(qasm) == qasm

    def test_multiple_qregs(self) -> None:
        """Handles circuits with multiple qreg declarations."""
        qasm = 'OPENQASM 2.0;\nqreg a[1];\nqreg b[1];\nh a[0];\n'
        result = ensure_measurements(qasm)
        assert "creg c_a[1];" in result
        assert "creg c_b[1];" in result
        assert "measure a[0] -> c_a[0];" in result
        assert "measure b[0] -> c_b[0];" in result

    def test_no_qreg_returns_unchanged(self) -> None:
        """Returns QASM unchanged if no qreg declaration found."""
        qasm = 'OPENQASM 2.0;\n'
        assert ensure_measurements(qasm) == qasm


class TestConvertCounts:
    """Tests for convert_counts function."""

    def test_dict_like_input(self) -> None:
        """Converts dict-like results with bool-sequence keys."""
        mock_results = {(True, True): 500, (False, False): 500}
        counts = convert_counts(mock_results)
        assert counts == {"11": 500, "00": 500}

    def test_empty_results(self) -> None:
        """Empty input returns empty dict."""
        assert convert_counts({}) == {}

    def test_single_qubit(self) -> None:
        """Single-qubit results produce single-char bitstrings."""
        mock_results = {(False,): 700, (True,): 300}
        counts = convert_counts(mock_results)
        assert counts == {"0": 700, "1": 300}

    def test_three_qubit(self) -> None:
        """Three-qubit results produce three-char bitstrings."""
        mock_results = {(True, False, True): 42}
        counts = convert_counts(mock_results)
        assert counts == {"101": 42}

    def test_list_keys(self) -> None:
        """Handles list keys (not just tuple) as bool sequences."""
        mock_results = {(False, True): 100}
        counts = convert_counts(mock_results)
        assert counts == {"01": 100}

    def test_pybind11_like_map(self) -> None:
        """Converts pybind11-like map (no .items(), iteration yields keys only)."""

        class FakeVectorBool:
            """Mimics pybind11 VectorBool: iterable of bools."""

            def __init__(self, bits: list[bool]) -> None:
                self._bits = bits

            def __iter__(self):
                return iter(self._bits)

            def __len__(self):
                return len(self._bits)

        class FakeMapVectorBoolInt:
            """Mimics pybind11 MapVectorBoolInt: no .items(), iter yields keys."""

            def __init__(self, data: dict) -> None:
                self._data = data

            def __iter__(self):
                return iter(self._data.keys())

            def __getitem__(self, key):
                return self._data[key]

        k1 = FakeVectorBool([True, False])
        k2 = FakeVectorBool([False, True])
        mock_results = FakeMapVectorBoolInt({k1: 300, k2: 700})
        counts = convert_counts(mock_results)
        assert counts == {"10": 300, "01": 700}


class TestSimulationConfig:
    """Tests for SimulationConfig dataclass."""

    def test_from_backend_statevector(self) -> None:
        """Creates config from statevector backend record."""
        backend = {
            "slug": "qb-sim-statevector",
            "provider_target_id": "qpp",
        }
        config = SimulationConfig.from_backend(backend)
        assert config.backend_id == "qpp"
        assert config.backend_type == "statevector"
        assert config.max_bond_dimension is None

    def test_from_backend_tensor_network(self) -> None:
        """Creates config from tensor network backend record."""
        backend = {
            "slug": "qb-sim-tensor-network",
            "provider_target_id": "tnqvm",
            "max_bond_dimension": 512,
            "svd_cutoff": 1e-6,
        }
        config = SimulationConfig.from_backend(backend)
        assert config.backend_id == "tnqvm"
        assert config.backend_type == "tensor-network"
        assert config.max_bond_dimension == 512
        assert config.svd_cutoff == 1e-6

    def test_from_backend_with_seed(self) -> None:
        """Preserves explicit seed and relocated native catalogue configuration."""
        backend = {
            "slug": "qb-sim-statevector",
            "provider_target_id": "qpp",
            "seed": 42,
            "remote_backend_database_path": "/opt/qristal/install-core/remote_backends.yaml",
        }
        config = SimulationConfig.from_backend(backend)
        assert config.seed == 42
        assert config.remote_backend_database_path == backend["remote_backend_database_path"]
        executor = ExecutorFactory.create_executor(
            "qb-sim-statevector", {"provider": "Quantum Brilliance", **backend})
        assert executor.config.remote_backend_database_path == backend["remote_backend_database_path"]

    def test_from_backend_unknown_slug_defaults(self) -> None:
        """Unknown slug defaults to statevector type."""
        backend = {"slug": "qb-sim-unknown", "provider_target_id": "qpp"}
        config = SimulationConfig.from_backend(backend)
        assert config.backend_type == "statevector"


class TestBackendRegistry:
    """Tests for backend registry."""

    def test_statevector_backend_exists(self) -> None:
        """Registry contains qb-sim-statevector."""
        assert "qb-sim-statevector" in SIMULATION_BACKENDS
        sv = SIMULATION_BACKENDS["qb-sim-statevector"]
        assert sv["provider"] == "Quantum Brilliance"
        assert sv["provider_target_id"] == "qpp"
        assert sv["qubit_count"] == 28
        assert sv["pricing"]["perShot"] == 0

    def test_tensor_network_backend_exists(self) -> None:
        """Registry contains qb-sim-tensor-network."""
        assert "qb-sim-tensor-network" in SIMULATION_BACKENDS
        tn = SIMULATION_BACKENDS["qb-sim-tensor-network"]
        assert tn["provider_target_id"] == "tnqvm"
        assert tn["qubit_count"] == 100

    def test_all_backends_have_required_fields(self) -> None:
        """Every backend has slug, provider, device_type, pricing."""
        required = {"slug", "name", "provider", "device_type", "provider_target_id", "qubit_count", "pricing"}
        for slug, backend in SIMULATION_BACKENDS.items():
            missing = required - set(backend.keys())
            assert not missing, f"{slug} missing fields: {missing}"


class TestValidateQubitLimit:
    """Tests for _validate_qubit_limit."""

    def test_within_limit_passes(self) -> None:
        """No error when qubit count is within limit."""
        config = SimulationConfig(backend_id="qpp", backend_type="statevector", num_qubits=10)
        _validate_qubit_limit(config)  # Should not raise

    def test_at_limit_passes(self) -> None:
        """No error when qubit count equals limit."""
        config = SimulationConfig(backend_id="qpp", backend_type="statevector", num_qubits=28)
        _validate_qubit_limit(config)  # Should not raise

    def test_exceeds_limit_raises(self) -> None:
        """Raises ValueError when qubit count exceeds limit."""
        config = SimulationConfig(backend_id="qpp", backend_type="statevector", num_qubits=29)
        with pytest.raises(ValueError, match="supports up to 28 qubits"):
            _validate_qubit_limit(config)

    def test_tensor_network_higher_limit(self) -> None:
        """Tensor network has higher qubit limit (100)."""
        config = SimulationConfig(backend_id="tnqvm", backend_type="tensor-network", num_qubits=80)
        _validate_qubit_limit(config)  # Should not raise

    def test_density_matrix_14_qubit_limit(self) -> None:
        """Density matrix backend limited to 14 qubits."""
        config = SimulationConfig(backend_id="cudaq:dm", backend_type="density-matrix", num_qubits=15)
        with pytest.raises(ValueError, match="supports up to 14 qubits"):
            _validate_qubit_limit(config)

    def test_unknown_backend_defaults_to_28(self) -> None:
        """Unknown backend ID defaults to 28 qubit limit."""
        config = SimulationConfig(backend_id="unknown", backend_type="custom", num_qubits=29)
        with pytest.raises(ValueError):
            _validate_qubit_limit(config)


class TestGpuBackendRegistry:
    """Tests for GPU backend registry."""

    def test_gpu_backends_have_required_fields(self) -> None:
        """Every GPU backend has required fields."""
        from marqov.simulation.backends import GPU_SIMULATION_BACKENDS

        required = {"slug", "name", "provider", "device_type", "provider_target_id", "qubit_count", "pricing"}
        for slug, backend in GPU_SIMULATION_BACKENDS.items():
            missing = required - set(backend.keys())
            assert not missing, f"{slug} missing fields: {missing}"

    def test_density_matrix_in_gpu_backends(self) -> None:
        """Density matrix backend requires GPU (in GPU registry)."""
        from marqov.simulation.backends import GPU_SIMULATION_BACKENDS

        assert "qb-sim-density-matrix" in GPU_SIMULATION_BACKENDS


class TestQristalImportError:
    """Tests for the actionable ImportError when qristal isn't installed."""

    def test_import_error_is_actionable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When qristal.core is missing, _import_qristal_core gives install guidance."""
        import importlib

        real_import_module = importlib.import_module

        def fake_import_module(name: str, *args, **kwargs):
            if name == "qristal.core":
                raise ModuleNotFoundError("No module named 'qristal'")
            return real_import_module(name, *args, **kwargs)

        monkeypatch.setattr(importlib, "import_module", fake_import_module)
        with pytest.raises(ImportError, match="not distributed on PyPI"):
            _import_qristal_core()


class TestSimulationExecutor:
    """Tests for SimulationExecutor."""

    @pytest.mark.asyncio
    async def test_single_precision_gpu_target_is_preserved(self) -> None:
        config = SimulationConfig(
            backend_id="cudaq:custatevec_fp32", backend_type="gpu-statevector"
        )
        session = MagicMock()
        session.results = [[{(False,): 7}]]
        qristal = MagicMock()
        qristal.session.return_value = session
        with patch("marqov.simulation.executor._import_qristal_core", return_value=qristal):
            result = await SimulationExecutor(config).execute(Circuit().x(0), shots=7)
        assert session.acc == "cudaq:custatevec_fp32"
        assert result.counts == {"0": 7}
        assert result.metadata["engine"] == "cudaq:custatevec_fp32"
        session.run.assert_called_once()

    @pytest.mark.asyncio
    async def test_single_precision_gpu_qubit_limit_precedes_session(self) -> None:
        executor = SimulationExecutor(SimulationConfig(
            backend_id="cudaq:custatevec_fp32", backend_type="gpu-statevector"
        ))
        circuit = Circuit()
        for qubit in range(29):
            circuit.h(qubit)
        with (
            patch("marqov.simulation.executor._import_qristal_core") as import_core,
            pytest.raises(ValueError, match="supports up to 28 qubits"),
        ):
            await executor.execute(circuit, shots=7)
        import_core.assert_not_called()

    @pytest.mark.parametrize("target", ["example_hardware_device", "cudaq:unknown"])
    def test_unknown_local_targets_rejected_before_session(self, target) -> None:
        with (
            patch("marqov.simulation.executor._import_qristal_core") as import_core,
            pytest.raises(ValueError, match="Unsupported local simulator or hardware ID"),
        ):
            SimulationExecutor(SimulationConfig(backend_id=target, backend_type="statevector"))
        import_core.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_returns_execution_result(self) -> None:
        """Execute returns a properly structured ExecutionResult."""
        config = SimulationConfig(backend_id="qpp", backend_type="statevector")

        mock_session = MagicMock()
        mock_session.results = [[{(False, False): 500, (True, True): 500}]]
        mock_qristal = MagicMock()
        mock_qristal.session.return_value = mock_session

        with patch.dict("sys.modules", {"qristal": MagicMock(), "qristal.core": mock_qristal}):
            executor = SimulationExecutor(config)
            circuit = bell_state()
            result = await executor.execute(circuit, shots=1000)

        assert isinstance(result, ExecutionResult)
        assert result.backend == "qb-sim-statevector"
        assert result.shots == 1000
        assert result.counts == {"00": 500, "11": 500}

    @pytest.mark.asyncio
    async def test_execute_sets_session_params(self) -> None:
        """Execute configures session with correct backend and qubit count."""
        config = SimulationConfig(
            backend_id="qpp", backend_type="statevector", seed=42,
            remote_backend_database_path="/opt/qristal/install-core/remote_backends.yaml",
        )

        mock_session = MagicMock()
        mock_session.results = [[{(False,): 1000}]]
        mock_qristal = MagicMock()
        mock_qristal.session.return_value = mock_session

        with patch.dict("sys.modules", {"qristal": MagicMock(), "qristal.core": mock_qristal}):
            executor = SimulationExecutor(config)
            circuit = Circuit().h(0)
            await executor.execute(circuit, shots=1000)

        mock_session.init.assert_called_once()
        assert mock_session.acc == "qpp"
        assert mock_session.sn == 1000
        assert mock_session.seed == 42
        assert mock_session.remote_backend_database_path == config.remote_backend_database_path
        mock_session.run.assert_called_once()

    @pytest.mark.asyncio
    async def test_execute_rejects_too_many_qubits(self) -> None:
        """Execute raises ValueError when circuit exceeds qubit limit."""
        config = SimulationConfig(backend_id="qpp", backend_type="statevector")
        executor = SimulationExecutor(config)

        circuit = MagicMock(spec=Circuit)
        circuit.to_openqasm.return_value = 'OPENQASM 2.0;\nqreg q[30];\n'

        with (
            patch.object(executor, '_validate_circuit', return_value=circuit),
            pytest.raises(ValueError, match="supports up to 28 qubits"),
        ):
            await executor.execute(circuit, shots=100)

    @pytest.mark.asyncio
    async def test_execute_passes_tensor_network_params(self) -> None:
        """Execute passes bond dimension and SVD cutoff to session."""
        config = SimulationConfig(
            backend_id="tnqvm",
            backend_type="tensor-network",
            max_bond_dimension=256,
            svd_cutoff=1e-8,
        )

        mock_session = MagicMock()
        mock_session.results = [[{(False,): 100}]]
        mock_qristal = MagicMock()
        mock_qristal.session.return_value = mock_session

        with patch.dict("sys.modules", {"qristal": MagicMock(), "qristal.core": mock_qristal}):
            executor = SimulationExecutor(config)
            circuit = Circuit().h(0)
            await executor.execute(circuit, shots=100)

        assert mock_session.max_bond_dimension == 256
        mock_session.svd_cutoffs.__getitem__(0).__getitem__(0).__setitem__.assert_called_with(0, 1e-8)

    @pytest.mark.asyncio
    async def test_execute_passes_rel_svd_cutoff(self) -> None:
        """Execute passes rel_svd_cutoff to session via indexed access."""
        config = SimulationConfig(
            backend_id="tnqvm",
            backend_type="tensor-network",
            rel_svd_cutoff=1e-6,
        )

        mock_session = MagicMock()
        mock_session.results = [[{(False,): 100}]]
        mock_qristal = MagicMock()
        mock_qristal.session.return_value = mock_session

        with patch.dict("sys.modules", {"qristal": MagicMock(), "qristal.core": mock_qristal}):
            executor = SimulationExecutor(config)
            circuit = Circuit().h(0)
            await executor.execute(circuit, shots=100)

        mock_session.rel_svd_cutoffs.__getitem__(0).__getitem__(0).__setitem__.assert_called_with(0, 1e-6)

    @pytest.mark.asyncio
    async def test_execute_empty_circuit(self) -> None:
        """Circuit with no gates produces valid (trivial) results."""
        config = SimulationConfig(backend_id="qpp", backend_type="statevector")

        mock_session = MagicMock()
        mock_session.results = [[{(False,): 1000}]]
        mock_qristal = MagicMock()
        mock_qristal.session.return_value = mock_session

        circuit = MagicMock(spec=Circuit)
        circuit.to_openqasm.return_value = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\n'

        with (
            patch.dict("sys.modules", {"qristal": MagicMock(), "qristal.core": mock_qristal}),
            patch.object(SimulationExecutor, '_validate_circuit', return_value=circuit),
        ):
            executor = SimulationExecutor(config)
            result = await executor.execute(circuit, shots=1000)

        assert isinstance(result, ExecutionResult)
        assert result.counts == {"0": 1000}

    @pytest.mark.asyncio
    async def test_execute_metadata_includes_simulator(self) -> None:
        """Result metadata includes simulator name and qubit count."""
        config = SimulationConfig(backend_id="qpp", backend_type="statevector")

        mock_session = MagicMock()
        mock_session.results = [[{(False,): 100}]]
        mock_qristal = MagicMock()
        mock_qristal.session.return_value = mock_session

        with patch.dict("sys.modules", {"qristal": MagicMock(), "qristal.core": mock_qristal}):
            executor = SimulationExecutor(config)
            result = await executor.execute(Circuit().h(0), shots=100)

        assert result.metadata["simulator"] == "qpp"
        assert result.metadata["num_qubits"] >= 1


class TestFactoryIntegration:
    """Tests for ExecutorFactory Simulation support."""

    def test_create_simulation_executor(self) -> None:
        """Factory creates SimulationExecutor for Quantum Brilliance provider."""
        config = {
            "provider": "Quantum Brilliance",
            "slug": "qb-sim-statevector",
            "provider_target_id": "qpp",
        }
        executor = ExecutorFactory.create_executor("qb-sim-statevector", config)
        assert isinstance(executor, SimulationExecutor)

    def test_create_quantinuum_executor(self) -> None:
        """Factory creates QuantinuumExecutor for Quantinuum provider."""
        config = {
            "provider": "Quantinuum",
            "device_name": "H2-1",
            "simulator": "state-vector",
            "group": "test-group",
            "label": "test-label",
            "auth_provider": None,
            "api_handler": None,
            "compilation_config": None,
        }

        executor = ExecutorFactory.create_executor("h2-1", config)
        assert isinstance(executor, QuantinuumExecutor)

    def test_simulation_in_supported_providers(self) -> None:
        """Quantum Brilliance listed as a supported provider."""
        assert "Quantum Brilliance" in ExecutorFactory.get_supported_providers()

@pytest.mark.asyncio
async def test_current_session_flat_map_without_init():
    """Current Qristal constructs an initialized session and returns a flat map."""
    from types import SimpleNamespace

    class Session:
        results: ClassVar[dict[tuple[bool, ...], int]] = {(True, False): 32}
        def run(self):
            pass

    core = SimpleNamespace(session=Session)
    with patch.dict('sys.modules', {'qristal': MagicMock(), 'qristal.core': core}):
        result = await SimulationExecutor(SimulationConfig(
            backend_id='qpp', backend_type='statevector', seed=7,
        )).execute(Circuit().x(0).cz(0, 1), shots=32)
    assert result.counts == {'10': 32}
    assert result.metadata['vendor'] == 'Quantum Brilliance'
    assert result.metadata['engine'] == 'qpp'
    assert len(result.metadata['reproducibility']['counts_sha256']) == 64


class TestQBRemote:
    def config(self, **kwargs):
        from marqov.executors.qb_remote import QBRemoteConfig
        return QBRemoteConfig(endpoint="https://qb.example/", target="qdk-fixture", account="fixture", token="fixture-only", **kwargs)

    @pytest.mark.asyncio
    async def test_native_payload_and_retained_readback(self, monkeypatch):
        from marqov.circuits import Circuit
        from marqov.executors.qb_remote import QBRemoteExecutor
        e = QBRemoteExecutor(self.config())
        calls = []
        def request(method, path, deadline, body=None):
            calls.append((method, path, body))
            if method == "POST":
                assert body["circuit"] == ["Rx(q[0],3.1415926535897931)", "CZ(q[0],q[1])"]
                assert body["measure"] == [[0, 0], [1, 1]]
                return {"id": 7}
            return {"data": [[1, 0], [1, 0]]}
        monkeypatch.setattr(e, "_request", request)
        result = await e.execute(Circuit().rx(3.141592653589793, 0).cz(0, 1), shots=2)
        assert result.counts == {"10": 2}
        assert result.metadata["access_path"] == "direct"
        assert (await e.readback(e.last_job)).counts == result.counts
        assert [x[0] for x in calls] == ["POST", "GET", "GET"]
        other = QBRemoteExecutor(self.config())
        from dataclasses import replace
        for field in ("endpoint", "account", "target", "model"):
            with pytest.raises(ValueError, match="mismatch"):
                await other.readback(replace(e.last_job, **{field: "different"}))
        assert not await e.cancel("7")
        from marqov.executors.base import DeviceStatus
        assert await e.get_status() == DeviceStatus("maintenance", None, None)

    @pytest.mark.asyncio
    async def test_uncertain_post_never_replays(self, monkeypatch):
        from marqov.circuits import Circuit
        from marqov.executors.qb_remote import QBRemoteExecutionError, QBRemoteExecutor
        e = QBRemoteExecutor(self.config())
        calls = []
        def fail(*args):
            calls.append(args)
            raise TimeoutError("secret must not escape")
        monkeypatch.setattr(e, "_request", fail)
        with pytest.raises(QBRemoteExecutionError) as error:
            await e.execute(Circuit().rx(1, 0), shots=1)
        assert len(calls) == 1 and error.value.acceptance_unknown and e.last_job is None
        assert "secret" not in str(error.value)

    @staticmethod
    async def _cancel_during_post(e, monkeypatch, hold):
        import asyncio
        import threading
        sent, calls = threading.Event(), []
        def request(method, path, deadline, body=None):
            calls.append(method)
            sent.set()
            hold()
            return {"id": 7}
        monkeypatch.setattr(e, "_request", request)
        task = asyncio.ensure_future(e.execute(Circuit().rx(1.0, 0), shots=1))
        await asyncio.to_thread(sent.wait, 5)
        task.cancel()
        return task, calls

    @pytest.mark.asyncio
    async def test_cancel_during_post_keeps_answered_job_identity(self, monkeypatch):
        import asyncio
        import time

        from marqov.executors.qb_remote import QBRemoteExecutor
        e = QBRemoteExecutor(self.config())
        task, calls = await self._cancel_during_post(e, monkeypatch, lambda: time.sleep(0.2))
        with pytest.raises(asyncio.CancelledError) as error:
            await task
        assert e.last_job is not None and e.last_job.job_id == 7
        assert any("QB circuit 7" in note for note in error.value.__notes__)
        assert calls == ["POST"]

    @pytest.mark.asyncio
    async def test_cancel_during_unanswered_post_stays_cancelled(self, monkeypatch, caplog):
        import asyncio
        import logging
        import threading

        from marqov.executors.qb_remote import QBRemoteExecutor
        monkeypatch.setattr("marqov.executors._blocking._CANCEL_WAIT_SECONDS", 0.05)
        e = QBRemoteExecutor(self.config())
        release = threading.Event()
        with caplog.at_level(logging.WARNING, logger="marqov.executors._blocking"):
            try:
                task, calls = await self._cancel_during_post(e, monkeypatch, lambda: release.wait(5))
                with pytest.raises(asyncio.CancelledError) as error:
                    await task
                assert task.cancelled() and error.value.acceptance_unknown
                assert any("acceptance unknown" in note for note in error.value.__notes__)
                assert calls == ["POST"] and e.last_job is None
            finally:
                release.set()
            for _ in range(100):
                if "QB circuit 7" in caplog.text:
                    break
                await asyncio.sleep(0.02)
        # A reply after the caller stopped waiting is logged, never replayed.
        assert "QB circuit 7" in caplog.text and calls == ["POST"]

    @pytest.mark.asyncio
    async def test_wait_for_timeout_during_unanswered_post_surfaces_timeout(self, monkeypatch):
        import asyncio
        import threading

        from marqov.executors.qb_remote import QBRemoteExecutor
        monkeypatch.setattr("marqov.executors._blocking._CANCEL_WAIT_SECONDS", 0.05)
        e = QBRemoteExecutor(self.config())
        release = threading.Event()
        monkeypatch.setattr(e, "_request", lambda *args: (release.wait(5), {"id": 7})[1])
        try:
            with pytest.raises(TimeoutError) as error:
                await asyncio.wait_for(e.execute(Circuit().rx(1.0, 0), shots=1), 0.2)
        finally:
            release.set()
        interruption = error.value.__cause__
        assert isinstance(interruption, asyncio.CancelledError) and interruption.acceptance_unknown
        assert any("acceptance unknown" in note for note in interruption.__notes__)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("data", [[], [[True]], [[2]], [[0, 1]], "bad"])
    async def test_invalid_results_keep_known_identity(self, monkeypatch, data):
        from marqov.circuits import Circuit
        from marqov.executors.qb_remote import QBRemoteExecutionError, QBRemoteExecutor
        e = QBRemoteExecutor(self.config())
        monkeypatch.setattr(e, "_request", lambda method, *args: {"id": 7} if method == "POST" else {"data": data})
        with pytest.raises(QBRemoteExecutionError) as error:
            await e.execute(Circuit().rx(1, 0), shots=1)
        assert error.value.job_id == 7 and not error.value.acceptance_unknown
        assert e.last_job.job_id == 7

    @pytest.mark.asyncio
    async def test_unsupported_workload_no_contact(self, monkeypatch):
        from marqov.circuits import Circuit
        from marqov.executors.qb_remote import QBRemoteExecutor
        e = QBRemoteExecutor(self.config())
        monkeypatch.setattr(e, "_request", lambda *args: pytest.fail("contact"))
        with pytest.raises(ValueError, match="native"):
            await e.execute(Circuit().h(0))

    def test_explicit_factory_preserves_local(self):
        from marqov.executors.qb_remote import QBRemoteExecutor
        config = {"provider": "Quantum Brilliance", "access_path": "remote", "endpoint": "https://qb.example", "target": "fixture", "account": "fixture", "token": "fixture"}
        assert isinstance(ExecutorFactory.create_executor("qb-fixture", config), QBRemoteExecutor)
        assert isinstance(ExecutorFactory.create_executor("qb-sim-statevector", {"provider": "Quantum Brilliance"}), SimulationExecutor)
        with pytest.raises(ValueError):
            ExecutorFactory.create_executor("qb-fixture", {**config, "access_path": "unknown"})

    def test_http_no_retry_redirect_and_verified_tls(self, monkeypatch):
        import time

        from marqov.executors.qb_remote import QBRemoteExecutor
        calls = []
        class Response:
            status_code = 401
            def __enter__(self): return self
            def __exit__(self, *args): pass
        class Session:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def mount(self, scheme, adapter): assert adapter.max_retries.total == 0
            def request(self, *args, **kwargs):
                calls.append(kwargs)
                assert self.trust_env is False
                return Response()
        monkeypatch.setattr("marqov.executors.qb_remote.requests.Session", Session)
        with pytest.raises(RuntimeError):
            QBRemoteExecutor(self.config())._request("POST", "api/v1/circuits", time.monotonic() + 10, {})
        assert len(calls) == 1 and calls[0]["verify"] is True and calls[0]["allow_redirects"] is False

    @pytest.mark.parametrize("document", ['{"id":1,"id":2}', '{"id":NaN}', '{"id":1e309}', '{"id":1,"nested":{"x":1,"x":2}}'])
    def test_ambiguous_json_refused(self, document):
        from marqov.executors.qb_remote import _json_object
        with pytest.raises(ValueError):
            _json_object(document)

    def test_blocking_headers_cannot_exceed_caller_deadline(self, monkeypatch):
        import threading
        import time

        from marqov.executors.qb_remote import QBRemoteExecutor
        e = QBRemoteExecutor(self.config())
        release = threading.Event()
        monkeypatch.setattr(e, "_request_unbounded", lambda *args: release.wait(1))
        start = time.monotonic()
        try:
            with pytest.raises(RuntimeError, match="deadline"):
                e._request("POST", "api/v1/circuits", start + 0.02, {})
            assert time.monotonic() - start < 0.5
        finally:
            release.set()

    def test_local_hardware_catalogue_path_cannot_bypass_remote(self):
        with pytest.raises(ValueError, match="remote"):
            SimulationExecutor(SimulationConfig(backend_id="example_hardware_device", backend_type="statevector", remote_backend_database_path="fixture.yaml"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shots,accepted",
    [(np.int64(16), True), (np.uint8(16), True), (True, False), (3.0, False), (0, False)],
)
async def test_qristal_shots_accept_numpy_integers_only(shots, accepted):
    config = SimulationConfig(
        backend_id="cudaq:custatevec_fp32", backend_type="gpu-statevector"
    )
    executor = SimulationExecutor(config)
    if not accepted:
        with pytest.raises(ValueError, match="positive integer"):
            await executor.execute(Circuit().x(0), shots=shots)
        return
    session = MagicMock()
    session.results = [[{(False,): 16}]]
    qristal = MagicMock()
    qristal.session.return_value = session
    with patch("marqov.simulation.executor._import_qristal_core", return_value=qristal):
        result = await executor.execute(Circuit().x(0), shots=shots)
    assert result.counts == {"0": 16}
    assert type(session.sn) is int
