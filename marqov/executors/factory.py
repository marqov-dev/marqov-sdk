"""Executor factory for multi-cloud quantum backend support.

This module provides a factory pattern for creating executors based on provider.
Supports AWS Braket, Quantinuum, IBM Quantum, Azure Quantum, IonQ Direct API,
Rigetti QCS, CUDA-Q, Quantum Brilliance, Alice & Bob, Qilimanjaro,
PennyLane Lightning, CUNQA, and the Local simulator.

Example:
    >>> backend_config = {
    ...     "provider": "AWS Braket",
    ...     "device_arn": "arn:aws:braket:::device/quantum-simulator/amazon/sv1",
    ...     "s3_bucket": "my-bucket",
    ...     "s3_prefix": "jobs",
    ... }
    >>> executor = ExecutorFactory.create_executor("sv1", backend_config)
    >>> result = await executor.execute(circuit, shots=1000)
"""

from __future__ import annotations

import numbers
from collections.abc import Callable
from typing import Any, ClassVar

from marqov.executors._params import (
    DEFAULT_AZURE_LOCATION,
    DEFAULT_IBM_OPTIMIZATION_LEVEL,
    DEFAULT_S3_PREFIX,
    normalize_backend_params,
)
from marqov.executors.alice_bob import AliceBobExecutor, AliceBobExecutorConfig
from marqov.executors.azure import AzureQuantumExecutor, AzureQuantumExecutorConfig
from marqov.executors.base import BaseExecutor
from marqov.executors.braket import BraketExecutor, BraketExecutorConfig
from marqov.executors.cudaq import _SLUG_TO_TARGET, CudaqExecutor, CudaqExecutorConfig
from marqov.executors.cunqa import (
    CUNQAExecutor,
    CUNQAExecutorConfig,
    _validate_n_qpus,
    _validate_seconds,
)
from marqov.executors.ibm import IBMExecutor, IBMExecutorConfig, normalize_ibm_connection
from marqov.executors.ionq import IonQExecutor, IonQExecutorConfig
from marqov.executors.lightning import LightningExecutor, LightningExecutorConfig
from marqov.executors.local import LocalExecutor, LocalExecutorConfig
from marqov.executors.qb_remote import QBRemoteConfig, QBRemoteExecutor
from marqov.executors.qilisdk import QiliSDKExecutor, QiliSDKExecutorConfig
from marqov.executors.quantinuum import QuantinuumExecutor, QuantinuumExecutorConfig
from marqov.executors.rigetti import RigettiExecutor, RigettiExecutorConfig
from marqov.executors.speqtrum import SpeQtrumExecutor, SpeQtrumExecutorConfig
from marqov.simulation.config import SimulationConfig
from marqov.simulation.executor import SimulationExecutor


class ExecutorFactory:
    """Factory for creating quantum executors based on provider.

    Supports multiple quantum cloud providers through a unified interface.
    Each provider has its own executor implementation that inherits from
    BaseExecutor, ensuring consistent behavior across providers.

    Supported Providers:
        - AWS Braket: Simulators (SV1, DM1, TN1) and QPUs (IonQ, Rigetti, IQM, QuEra)
        - IBM Quantum: Heron r2, Eagle processors via Qiskit Runtime SamplerV2
        - Azure Quantum: Quantinuum, IonQ, Rigetti (Qiskit/Cirq support; PASQAL is refused)
        - Quantinuum: Quantinuum devices and emulators (via pytket-quantinuum)
        - Rigetti QCS: Native pyQuil submission to Rigetti QPUs or the local QVM
        - CUDA-Q: NVIDIA GPU/CPU simulation, or IQM hardware via CUDA-Q's IQM target
        - Quantum Brilliance: routed through the local simulation backend.
          Requires ``qristal`` to be installed separately — it is not on
          PyPI and has no ``marqov[...]`` extra. Build it from source or use
          the official Docker image; see https://qristal.readthedocs.io/.
        - CUNQA: CESGA's distributed-QC emulator on a Slurm cluster. Requires
          ``cunqa`` built from source on the cluster; it is only imported when
          an executor is constructed without an injected client.
        - Local: QuantumFlow simulator (no cloud required). Optional ``seed``.
        - Alice & Bob: local logical-qubit emulator (see docs/alice-bob.md).
          Requires ``qiskit-alice-bob-provider`` installed in an isolated
          environment.
        - IonQ Direct: Native IonQ REST API (no AWS/Braket intermediary)
        - Qilimanjaro: qilisdk local simulators (QiliSim or QutipBackend).
          Install qualified ``qilisdk==0.3.0`` separately; older 0.1.8–0.2.x
          releases conflict with Marqov's numpy ceiling on Linux. QutipBackend
          additionally needs qutip and qutip-qip.
        - PennyLane Lightning: Xanadu's Lightning CPU simulators
          (``lightning.qubit``; ``lightning.kokkos`` with the
          ``marqov[lightning-kokkos]`` extra), run locally. The provider string
          is only the routing key: results record vendor, framework, engine,
          access path and compute provider as separate fields.

    Example:
        >>> from marqov.executors.factory import ExecutorFactory
        >>> backend_config = {
        ...     "provider": "AWS Braket",
        ...     "device_arn": "arn:aws:braket:...",
        ...     "s3_bucket": "my-bucket",
        ... }
        >>> executor = ExecutorFactory.create_executor("sv1", backend_config)
        >>> result = await executor.execute(circuit, shots=1000)
    """

    @classmethod
    def create_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> BaseExecutor:
        """Create an executor for the given backend.

        Args:
            backend_slug: Backend identifier (e.g., "sv1", "ibm-kyoto")
            backend_config: Backend configuration from database, must include:
                - provider: Provider name ("AWS Braket", "IBM Quantum", etc.)
                - Provider-specific fields (device_arn for Braket, etc.)

        Returns:
            Configured executor instance ready for circuit execution.

        Raises:
            ValueError: If provider is not supported or config is invalid.

        Example:
            >>> config = {
            ...     "provider": "AWS Braket",
            ...     "device_arn": "arn:aws:braket:...",
            ...     "s3_bucket": "amazon-braket-my-bucket",
            ...     "s3_prefix": "jobs",
            ... }
            >>> executor = ExecutorFactory.create_executor("sv1", config)
        """
        provider = backend_config.get("provider")

        if not provider:
            raise ValueError(f"Backend config missing 'provider' field for {backend_slug}")

        # Handle local simulator
        if backend_slug == "local" or provider == "Local":
            return cls._create_local_executor(backend_config)

        if provider == "Alice & Bob":
            return AliceBobExecutor(AliceBobExecutorConfig(
                backend_name=backend_config.get("backend_name", "EMU:40Q:LOGICAL_NOISELESS"),
                mode=backend_config.get("mode", "local"),
                api_key=backend_config.get("api_key"),
                backend_options=backend_config.get("backend_options", {}),
                compute_provider=backend_config.get("compute_provider"),
                optimization_level=backend_config.get("optimization_level", 0),
                timeout_seconds=backend_config.get("timeout_seconds"),
            ))

        # Qilimanjaro qilisdk (local simulation or explicit SpeQtrum access)
        if provider == "Qilimanjaro":
            if backend_config.get("access_path") == "speqtrum":
                keys = ("device_code", "username", "api_key")
                if any(not backend_config.get(k) for k in keys):
                    raise ValueError("Explicit SpeQtrum device/account/key required")
                options = {k: backend_config[k] for k in keys}
                for k in ("api_url", "audience", "timeout_seconds", "request_timeout_seconds", "poll_interval_seconds"):
                    if k in backend_config:
                        options[k] = backend_config[k]
                return SpeQtrumExecutor(SpeQtrumExecutorConfig(**options))
            if backend_config.get("access_path") not in (None, "local"):
                raise ValueError("Unknown Qilimanjaro access_path")
            return cls._create_qilisdk_executor(backend_slug, backend_config)

        # CESGA CUNQA (Slurm-based distributed-QC emulator)
        if provider == "CUNQA":
            return cls._create_cunqa_executor(backend_slug, backend_config)

        # Xanadu PennyLane Lightning (local CPU simulators). Dispatched on the
        # provider only, never on slug, so no existing slug changes route.
        if provider == "PennyLane Lightning":
            return cls._create_lightning_executor(backend_slug, backend_config)

        # NVIDIA CUDA-Q (GPU/CPU statevector, direct IQM)
        if provider == "CUDA-Q" or backend_slug in _SLUG_TO_TARGET:
            return cls._create_cudaq_executor(backend_slug, backend_config)

        # AWS Braket
        if provider == "AWS Braket":
            return cls._create_braket_executor(backend_slug, backend_config)

        # IBM Quantum
        if provider == "IBM Quantum":
            return cls._create_ibm_executor(backend_slug, backend_config)

        # Quantinuum
        if provider == "Quantinuum":
            return cls._create_quantinuum_executor(backend_slug, backend_config)

        # Azure Quantum
        if provider == "Azure Quantum":
            return cls._create_azure_executor(backend_slug, backend_config)

        # IonQ Direct API
        if provider == "IonQ Direct":
            return cls._create_ionq_executor(backend_slug, backend_config)

        # Rigetti QCS (and local QVM)
        if provider == "Rigetti QCS":
            return cls._create_rigetti_executor(backend_slug, backend_config)

        # C++ simulation backends (qpp, tnqvm, cudaq, aer)
        if provider == "Quantum Brilliance":
            if backend_config.get("access_path") == "remote":
                keys = ("endpoint", "target", "account", "token")
                if any(not backend_config.get(k) for k in keys):
                    raise ValueError("Explicit QB endpoint/target/account/token required")
                options = {k: backend_config[k] for k in keys}
                for k in ("model", "timeout_seconds", "request_timeout_seconds", "poll_interval_seconds"):
                    if k in backend_config:
                        options[k] = backend_config[k]
                return QBRemoteExecutor(QBRemoteConfig(**options))
            if backend_config.get("access_path") not in (None, "local"):
                raise ValueError("Unknown Quantum Brilliance access_path")
            return cls._create_simulation_executor(backend_slug, backend_config)

        raise ValueError(
            f"Unsupported provider: {provider}. "
            f"Supported providers: {', '.join(cls.get_supported_providers())}."
        )

    @classmethod
    def _create_braket_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> BraketExecutor:
        """Create AWS Braket executor from configuration.

        Args:
            backend_slug: Backend slug (e.g., "sv1", "rigetti-ankaa-3")
            backend_config: Configuration with device_arn, s3_bucket, etc.

        Returns:
            Configured BraketExecutor instance.

        Raises:
            ValueError: If required fields are missing.
        """
        backend_config = normalize_backend_params(backend_config, stacklevel=4)
        required_fields = ["device_arn", "s3_bucket"]
        missing_fields = [f for f in required_fields if f not in backend_config]

        if missing_fields:
            raise ValueError(
                f"BraketExecutor config missing required fields for {backend_slug}: "
                f"{', '.join(missing_fields)}"
            )

        config = BraketExecutorConfig(
            device_arn=backend_config["device_arn"],
            s3_bucket=backend_config["s3_bucket"],
            s3_prefix=backend_config.get("s3_prefix") or DEFAULT_S3_PREFIX,
            aws_profile=backend_config.get("aws_profile"),
            aws_region=backend_config.get("region"),
            poll_interval_seconds=backend_config.get("poll_interval_seconds", 1.0),
            timeout_seconds=backend_config.get("timeout_seconds"),
        )

        return BraketExecutor(config)

    @classmethod
    def _create_quantinuum_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> QuantinuumExecutor:
        """Create Quantinuum executor from configuration.
        """
        required_fields = [
            "device_name",
        ]
        missing_fields = [f for f in required_fields if f not in backend_config]
        if missing_fields:
            raise ValueError(
                f"QuantinuumExecutor config missing required fields for {backend_slug}: "
                f"{', '.join(missing_fields)}"
            )

        config = QuantinuumExecutorConfig(
            device_name=backend_config["device_name"],
            simulator=backend_config.get("simulator", "state-vector"),
            group=backend_config.get("group"),
            label=backend_config.get("label", "job"),
            provider=backend_config.get("auth_provider"),
            machine_debug=backend_config.get("machine_debug", False),
            api_handler=backend_config.get("api_handler"),
            compilation_config=backend_config.get("compilation_config"),
            options=backend_config.get("options", {}),
            poll_interval_seconds=backend_config.get("poll_interval_seconds", 2.0),
            timeout_seconds=backend_config.get("timeout_seconds", 300.0),
            optimisation_level=backend_config.get("optimisation_level", 2),
        )
        return QuantinuumExecutor(config)

    @classmethod
    def _create_azure_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> AzureQuantumExecutor:
        """Create Azure Quantum executor from configuration.

        Args:
            backend_slug: Backend slug (e.g., "azure-ionq-simulator")
            backend_config: Configuration with Azure workspace details.

        Returns:
            Configured AzureQuantumExecutor instance.

        Raises:
            ValueError: If required fields are missing.
        """
        backend_config = normalize_backend_params(backend_config, stacklevel=4)
        required_fields = [
            "subscription_id",
            "resource_group",
            "workspace_name",
            "target",
        ]
        missing_fields = [f for f in required_fields if f not in backend_config]

        if missing_fields:
            raise ValueError(
                f"AzureQuantumExecutor config missing required fields for {backend_slug}: "
                f"{', '.join(missing_fields)}"
            )

        config = AzureQuantumExecutorConfig(
            subscription_id=backend_config["subscription_id"],
            resource_group=backend_config["resource_group"],
            workspace_name=backend_config["workspace_name"],
            location=backend_config.get("location", DEFAULT_AZURE_LOCATION),
            target=backend_config["target"],
            framework=backend_config.get("framework", "qiskit"),
            timeout_seconds=backend_config.get("timeout_seconds", 300.0),
            poll_interval_seconds=backend_config.get("poll_interval_seconds", 2.0),
        )

        return AzureQuantumExecutor(config)

    @classmethod
    def _create_ibm_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> IBMExecutor:
        """Create IBM Quantum executor from configuration.

        Args:
            backend_slug: Backend slug (e.g., "ibm-kingston", "ibm-brisbane")
            backend_config: Configuration with IBM Quantum credentials and options.

        Returns:
            Configured IBMExecutor instance.

        Raises:
            ValueError: If required fields are missing.
        """
        backend_config = normalize_backend_params(backend_config, stacklevel=4)
        # backend_name is required: map slug to IBM backend name if needed
        backend_name = backend_config.get(
            "backend_name",
            backend_slug.replace("-", "_"),
        )

        # One shared normaliser decides what channel/instance mean, so a stored
        # row written under the retired defaults still builds (with a warning)
        # and "" behaves exactly like an absent key on every path.
        channel, instance = normalize_ibm_connection(
            backend_config.get("channel"), backend_config.get("instance")
        )

        config = IBMExecutorConfig(
            backend_name=backend_name,
            channel=channel,
            instance=instance,
            token=backend_config.get("token"),
            optimization_level=backend_config.get(
                "optimization_level", DEFAULT_IBM_OPTIMIZATION_LEVEL
            ),
            resilience_level=backend_config.get("resilience_level", 1),
            poll_interval_seconds=backend_config.get("poll_interval_seconds", 2.0),
            timeout_seconds=backend_config.get("timeout_seconds"),
        )

        return IBMExecutor(config)

    @classmethod
    def _create_ionq_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> IonQExecutor:
        """Create an IonQ Direct API executor from configuration.

        The IonQ API key may be supplied via config or the IONQ_API_KEY
        environment variable, so no field is strictly required here.

        Args:
            backend_slug: Backend slug used as the IonQ target if not given
                (e.g. "simulator", "qpu.aria-1").
            backend_config: Configuration with optional target, api_key,
                base_url, api_version, noise_model, and polling options.

        Returns:
            Configured IonQExecutor instance.
        """
        # Only forward keys present in backend_config and rely on
        # IonQExecutorConfig's own defaults otherwise, so factory and dataclass
        # defaults can't drift apart. The target falls back to the backend slug.
        config_kwargs: dict[str, Any] = {
            "target": backend_config.get("target", backend_slug),
        }
        for key in (
            "api_key",
            "base_url",
            "poll_interval_seconds",
            "timeout_seconds",
            "noise_model",
            "api_version",
        ):
            if key in backend_config:
                config_kwargs[key] = backend_config[key]

        config = IonQExecutorConfig(**config_kwargs)

        return IonQExecutor(config)

    @classmethod
    def _create_rigetti_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> RigettiExecutor:
        """Create a Rigetti QCS executor from configuration.

        No field is strictly required: the quantum-processor id falls back to the
        backend slug, so ``{"provider": "Rigetti QCS"}`` with a ``"2q-qvm"`` slug
        runs against a local QVM without any cloud account.

        Args:
            backend_slug: Backend slug used as the quantum-processor id if not
                given (e.g. ``"2q-qvm"``, ``"Ankaa-3"``).
            backend_config: Configuration with optional quantum_processor_id,
                as_qvm, and timeout options.

        Returns:
            Configured RigettiExecutor instance.
        """
        # Only forward keys present in backend_config and rely on
        # RigettiExecutorConfig's own defaults otherwise, so factory and dataclass
        # defaults can't drift apart. The processor id falls back to the slug.
        config_kwargs: dict[str, Any] = {
            "quantum_processor_id": backend_config.get("quantum_processor_id", backend_slug),
        }
        for key in (
            "as_qvm",
            "compiler_timeout_seconds",
            "execution_timeout_seconds",
            "timeout_seconds",
        ):
            if key in backend_config:
                config_kwargs[key] = backend_config[key]

        config = RigettiExecutorConfig(**config_kwargs)

        return RigettiExecutor(config)

    @classmethod
    def _create_cudaq_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> CudaqExecutor:
        """Create an NVIDIA CUDA-Q executor from configuration.

        No field is strictly required for the CPU/GPU targets: the target falls
        back from the backend slug (``cudaq-cpu`` / ``cudaq-gpu`` / ``cudaq-iqm``)
        or an explicit ``target`` in the config. The ``iqm`` target additionally
        needs ``iqm_url`` (and a token via config or the ``IQM_TOKEN`` env var).

        Args:
            backend_slug: Backend slug; maps to a CUDA-Q target when it is one of
                ``cudaq-cpu`` / ``cudaq-gpu`` / ``cudaq-iqm``.
            backend_config: Optional ``target``, ``iqm_url``, ``iqm_token``,
                ``gpu_fallback_to_cpu``, ``seed``, ``target_options``.

        Returns:
            Configured CudaqExecutor instance.
        """
        target = backend_config.get("target") or _SLUG_TO_TARGET.get(backend_slug, "qpp-cpu")

        config_kwargs: dict[str, Any] = {"target": target}
        for key in ("iqm_url", "iqm_token", "gpu_fallback_to_cpu", "seed", "target_options"):
            if key in backend_config:
                config_kwargs[key] = backend_config[key]

        return CudaqExecutor(CudaqExecutorConfig(**config_kwargs))

    @classmethod
    def _create_qilisdk_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> QiliSDKExecutor:
        """Create a Qilimanjaro qilisdk local-simulator executor from configuration.

        No field is strictly required: the simulator falls back to "qilisim"
        (qilisdk's own C++ simulator, ships in the base package) unless
        "qutip" is requested, which needs qutip and qutip-qip installed.

        Args:
            backend_slug: Backend slug (e.g. "qilisdk-qilisim", "qilisdk-qutip").
            backend_config: Optional ``simulator`` ("qilisim" | "qutip").

        Returns:
            Configured QiliSDKExecutor instance.
        """
        simulator = backend_config.get("simulator", "qilisim")
        return QiliSDKExecutor(QiliSDKExecutorConfig(
            simulator=simulator, compute_provider=backend_config.get("compute_provider", "local")
        ))

    @classmethod
    def _create_cunqa_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> CUNQAExecutor:
        """Create a CUNQA executor from configuration.

        No field is required: each key mirrors a ``CUNQAExecutorConfig`` field
        and falls back to the dataclass default when absent. ``seed`` is
        inert (the executor does not apply it yet), so passing it raises
        ``ValueError`` rather than being silently ignored. The ``cunqa``
        package itself is imported only when the executor is constructed.

        Args:
            backend_slug: Backend slug (unused for routing).
            backend_config: Optional ``n_qpus``, ``walltime``, ``simulator``,
                ``co_located``, ``classical_comm``, ``quantum_comm``,
                ``mem_per_qpu_gb``, ``startup_timeout_s``, ``poll_interval_s``.

        Returns:
            Configured CUNQAExecutor instance.
        """
        # Fields the dataclass validates itself are checked with its own
        # validators, so the factory accepts exactly what CUNQAExecutorConfig
        # accepts; the error is wrapped to name the config key.
        validated_fields: dict[str, Callable[[Any], object]] = {
            "n_qpus": _validate_n_qpus,
            "startup_timeout_s": lambda v: _validate_seconds("startup_timeout_s", v),
            "poll_interval_s": lambda v: _validate_seconds("poll_interval_s", v),
        }
        # Expected type per remaining CUNQAExecutorConfig field, checked here so
        # a bad value is reported against its config key.
        field_types: dict[str, type] = {
            "walltime": str,
            "simulator": str,
            "co_located": bool,
            "classical_comm": bool,
            "quantum_comm": bool,
            "mem_per_qpu_gb": int,
        }
        if "seed" in backend_config:
            raise ValueError(
                "CUNQA config key 'seed' is not applied yet (CUNQAExecutorConfig.seed "
                "is reserved and never reaches run()); omit the key"
            )
        kwargs: dict[str, Any] = {}
        for key, validate in validated_fields.items():
            if key not in backend_config:
                continue
            value = backend_config[key]
            try:
                validate(value)
            except ValueError as exc:
                raise ValueError(
                    f"CUNQA config key {key!r} is invalid (got {type(value).__name__}): {exc}"
                ) from exc
            kwargs[key] = value
        for key, expected in field_types.items():
            if key not in backend_config:
                continue
            value = backend_config[key]
            # bool is an int subclass; it is only valid where bool is expected.
            if isinstance(value, bool) != (expected is bool) or not isinstance(value, expected):
                raise ValueError(
                    f"CUNQA config key {key!r} must be {expected.__name__}, "
                    f"got {type(value).__name__}"
                )
            kwargs[key] = value
        return CUNQAExecutor(CUNQAExecutorConfig(**kwargs))

    # Backend slug -> PennyLane device name, for configs that give no ``device``.
    _LIGHTNING_SLUG_TO_DEVICE: ClassVar[dict[str, str]] = {
        "lightning-qubit": "lightning.qubit",
        "lightning-kokkos": "lightning.kokkos",
        "lightning-gpu": "lightning.gpu",
        "lightning-tensor": "lightning.tensor",
    }

    @classmethod
    def _create_local_executor(cls, backend_config: dict[str, Any]) -> LocalExecutor:
        """Create a local QuantumFlow executor from configuration.

        Optional key: ``seed``, a non-negative integer (numpy integers are
        accepted and stored as ``int``). Absent or None leaves the run unseeded.

        Raises:
            ValueError: If ``seed`` is not a non-negative integer.
        """
        seed = backend_config.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
                raise ValueError(
                    f"Local config key 'seed' must be a non-negative integer or None, "
                    f"got {seed!r} ({type(seed).__name__})"
                )
            seed = int(seed)
        return LocalExecutor(LocalExecutorConfig(seed=seed))

    @classmethod
    def _create_lightning_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> LightningExecutor:
        """Create a PennyLane Lightning executor from configuration.

        The device comes from ``device`` in the config, else from the slug
        (``lightning-qubit`` / ``lightning-kokkos``; ``lightning-gpu`` and
        ``lightning-tensor`` resolve; GPU requires its real qualification
        gate and tensor uses an explicit unseeded version2 record). Optional keys: ``seed``, ``precision``, ``compute_provider``.

        Raises:
            ValueError: If neither ``device`` nor a known slug names the device.
        """
        device = backend_config.get("device") or cls._LIGHTNING_SLUG_TO_DEVICE.get(backend_slug)
        if not device:
            raise ValueError(
                f"PennyLane Lightning config for {backend_slug} needs a 'device' "
                f"(e.g. 'lightning.qubit') or a slug in "
                f"{sorted(cls._LIGHTNING_SLUG_TO_DEVICE)}."
            )
        config_kwargs: dict[str, Any] = {"device": device}
        for key in ("seed", "precision", "compute_provider", "tensor_method", "tensor_worksize_pref",
                    "tensor_max_bond_dim", "tensor_cutoff", "tensor_cutoff_mode"):
            if key in backend_config:
                config_kwargs[key] = backend_config[key]
        return LightningExecutor(LightningExecutorConfig(**config_kwargs))

    @classmethod
    def _create_simulation_executor(
        cls,
        backend_slug: str,
        backend_config: dict[str, Any],
    ) -> SimulationExecutor:
        """Create simulation executor from configuration.

        Args:
            backend_slug: Backend slug (e.g., "qb-sim-statevector")
            backend_config: Configuration with provider_target_id and optional params.

        Returns:
            Configured SimulationExecutor instance.
        """
        config = SimulationConfig.from_backend(backend_config)
        return SimulationExecutor(config)

    @classmethod
    def get_supported_providers(cls) -> list[str]:
        """Get list of supported providers.

        Returns:
            List of provider names.

        Example:
            >>> ExecutorFactory.get_supported_providers()
            ['AWS Braket', 'IBM Quantum', 'Azure Quantum', 'IonQ Direct', 'Rigetti QCS', 'Quantum Brilliance', 'CUDA-Q', 'Local', 'Quantinuum', 'Qilimanjaro', 'PennyLane Lightning', 'Alice & Bob', 'CUNQA']
        """
        return [
            "AWS Braket",
            "IBM Quantum",
            "Azure Quantum",
            "IonQ Direct",
            "Rigetti QCS",
            "Quantum Brilliance",
            "CUDA-Q",
            "Local",
            "Quantinuum",
            "Qilimanjaro",
            "PennyLane Lightning",
            "Alice & Bob",
            "CUNQA",
        ]

    @classmethod
    def is_provider_supported(cls, provider: str) -> bool:
        """Check if a provider is currently supported.

        Args:
            provider: Provider name to check.

        Returns:
            True if provider is supported, False otherwise.

        Example:
            >>> ExecutorFactory.is_provider_supported("AWS Braket")
            True
            >>> ExecutorFactory.is_provider_supported("IBM Quantum")
            True
        """
        return provider in cls.get_supported_providers()
