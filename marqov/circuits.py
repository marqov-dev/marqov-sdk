"""Backend-agnostic quantum circuit abstraction.

This module wraps QuantumFlow to provide a simple, fluent API for
building quantum circuits that can be transpiled to any backend.

Example:
    >>> from marqov.circuits import Circuit
    >>> circuit = Circuit().h(0).cnot(0, 1)
    >>> braket_circ = circuit.to_braket()
    >>> state = circuit.simulate()
"""

from __future__ import annotations

import re
from numbers import Integral
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import quantumflow as qf

from marqov._optional import require_braket, require_cirq, require_qiskit

if TYPE_CHECKING:
    from braket.circuits import Circuit as BraketCircuit
    from pennylane.tape import QuantumScript  # type: ignore[import-untyped]
    from pyquil import Program as PyQuilProgram


def _json_numeric_scalar(value: Any) -> Any:
    """Unbox NumPy integers/floats without narrowing extended precision."""
    if isinstance(value, (np.integer, np.floating)):
        scalar = value.item()
        if type(scalar) in (int, float):
            return scalar
    return value


def _require_distinct(*qubits: int) -> None:
    """Reject a gate on a repeated qubit, which has no defined action.

    QuantumFlow accepts one and simulates a wrong state, and exporters disagree:
    Qiskit raises while pyQuil writes invalid Quil such as ``CNOT 1 1``.
    """
    if len(set(qubits)) != len(qubits):
        raise ValueError(f"A multi-qubit gate needs distinct qubits, got {list(qubits)}")


class Circuit:
    """Backend-agnostic quantum circuit.

    Provides a fluent API for building circuits that can be converted
    to any supported backend (Braket, Qiskit, Cirq, PyQuil).

    Qubits are nonnegative integer indices. The circuit width is the largest
    index any gate touches plus one, or the declared width if that is larger
    (``Circuit(num_qubits=6)``, or a Qiskit or OpenQASM import, which keeps
    the source's declared qubits). So ``Circuit().x(2)`` has three qubits:
    an index below the width that no gate touches is an identity wire, kept
    in simulation and in counts keys rather than removed. Qubit ``i`` is
    always register index ``i`` in an export (labels are never compacted),
    and character ``i`` of a counts key from ``LocalExecutor``, so qubit 0 is
    the leftmost character (``Circuit().x(2)`` yields ``{"001": shots}``).
    Each exporter's docstring says how it carries identity wires.

    Example:
        >>> circuit = Circuit()
        >>> circuit.h(0).cnot(0, 1)  # Bell state
        >>> result = circuit.simulate()
    """

    def __init__(self, num_qubits: int | None = None) -> None:
        """Initialize an empty circuit.

        Args:
            num_qubits: Declared width. The circuit has at least this many
                qubits even if no gate touches the upper ones. ``None`` (the
                default) infers the width from the gates alone.

        Raises:
            ValueError: If ``num_qubits`` is not a nonnegative integer.
        """
        if num_qubits is not None and (
            isinstance(num_qubits, (bool, np.bool_))
            or not isinstance(num_qubits, Integral)
            or num_qubits < 0
        ):
            raise ValueError(
                f"num_qubits must be a nonnegative integer, got {num_qubits!r}"
            )
        self._qf = qf.Circuit()
        self._declared_width: int | None = None if num_qubits is None else int(num_qubits)

    # Single-qubit gates

    def h(self, qubit: int) -> Circuit:
        """Apply Hadamard gate.

        Args:
            qubit: Target qubit index.

        Returns:
            Self for method chaining.
        """
        self._qf += qf.H(qubit)
        return self

    def x(self, qubit: int) -> Circuit:
        """Apply Pauli-X (NOT) gate.

        Args:
            qubit: Target qubit index.

        Returns:
            Self for method chaining.
        """
        self._qf += qf.X(qubit)
        return self

    def y(self, qubit: int) -> Circuit:
        """Apply Pauli-Y gate.

        Args:
            qubit: Target qubit index.

        Returns:
            Self for method chaining.
        """
        self._qf += qf.Y(qubit)
        return self

    def z(self, qubit: int) -> Circuit:
        """Apply Pauli-Z gate.

        Args:
            qubit: Target qubit index.

        Returns:
            Self for method chaining.
        """
        self._qf += qf.Z(qubit)
        return self

    def s(self, qubit: int) -> Circuit:
        """Apply S (phase) gate.

        Args:
            qubit: Target qubit index.

        Returns:
            Self for method chaining.
        """
        self._qf += qf.S(qubit)
        return self

    def t(self, qubit: int) -> Circuit:
        """Apply T gate.

        Args:
            qubit: Target qubit index.

        Returns:
            Self for method chaining.
        """
        self._qf += qf.T(qubit)
        return self

    # Rotation gates

    def rx(self, angle: float, qubit: int) -> Circuit:
        """Apply Rx rotation gate.

        Args:
            angle: Rotation angle in radians.
            qubit: Target qubit index.

        Returns:
            Self for method chaining.
        """
        self._qf += qf.Rx(angle, qubit)
        return self

    def ry(self, angle: float, qubit: int) -> Circuit:
        """Apply Ry rotation gate.

        Args:
            angle: Rotation angle in radians.
            qubit: Target qubit index.

        Returns:
            Self for method chaining.
        """
        self._qf += qf.Ry(angle, qubit)
        return self

    def rz(self, angle: float, qubit: int) -> Circuit:
        """Apply Rz rotation gate.

        Args:
            angle: Rotation angle in radians.
            qubit: Target qubit index.

        Returns:
            Self for method chaining.
        """
        self._qf += qf.Rz(angle, qubit)
        return self

    # Two-qubit gates

    def cnot(self, control: int, target: int) -> Circuit:
        """Apply CNOT (CX) gate.

        Args:
            control: Control qubit index.
            target: Target qubit index.

        Returns:
            Self for method chaining.
        """
        _require_distinct(control, target)
        self._qf += qf.CNot(control, target)
        return self

    def cx(self, control: int, target: int) -> Circuit:
        """Apply CX gate (alias for cnot).

        Args:
            control: Control qubit index.
            target: Target qubit index.

        Returns:
            Self for method chaining.
        """
        return self.cnot(control, target)

    def cz(self, control: int, target: int) -> Circuit:
        """Apply CZ gate.

        Args:
            control: Control qubit index.
            target: Target qubit index.

        Returns:
            Self for method chaining.
        """
        _require_distinct(control, target)
        self._qf += qf.CZ(control, target)
        return self

    def swap(self, qubit0: int, qubit1: int) -> Circuit:
        """Apply SWAP gate.

        Args:
            qubit0: First qubit index.
            qubit1: Second qubit index.

        Returns:
            Self for method chaining.
        """
        _require_distinct(qubit0, qubit1)
        self._qf += qf.Swap(qubit0, qubit1)
        return self

    # Three-qubit gates

    def ccx(self, control1: int, control2: int, target: int) -> Circuit:
        """Apply Toffoli (CCX, controlled-controlled-NOT) gate.

        Flips ``target`` if and only if both ``control1`` and ``control2``
        are in the |1⟩ state.

        Args:
            control1: First control qubit index.
            control2: Second control qubit index.
            target: Target qubit index.

        Returns:
            Self for method chaining.
        """
        _require_distinct(control1, control2, target)
        self._qf += qf.CCNot(control1, control2, target)
        return self

    def toffoli(self, control1: int, control2: int, target: int) -> Circuit:
        """Apply Toffoli gate (alias for ccx).

        Args:
            control1: First control qubit index.
            control2: Second control qubit index.
            target: Target qubit index.

        Returns:
            Self for method chaining.
        """
        return self.ccx(control1, control2, target)

    def cswap(self, control: int, target0: int, target1: int) -> Circuit:
        """Apply Fredkin (CSWAP, controlled-SWAP) gate.

        Swaps ``target0`` and ``target1`` if and only if ``control`` is in
        the |1⟩ state.

        Args:
            control: Control qubit index.
            target0: First target qubit index.
            target1: Second target qubit index.

        Returns:
            Self for method chaining.
        """
        _require_distinct(control, target0, target1)
        self._qf += qf.CSwap(control, target0, target1)
        return self

    def fredkin(self, control: int, target0: int, target1: int) -> Circuit:
        """Apply Fredkin gate (alias for cswap).

        Args:
            control: Control qubit index.
            target0: First target qubit index.
            target1: Second target qubit index.

        Returns:
            Self for method chaining.
        """
        return self.cswap(control, target0, target1)

    # Backend conversion methods

    def to_braket(self) -> BraketCircuit:
        """Convert to Amazon Braket circuit.

        Qubit ``i`` stays Braket qubit ``i``; labels are not compacted. A
        Braket circuit has no register width, and not every Braket QPU lists
        the ``i`` gate among its supported operations, so no identity is
        exported, not even an ``I`` gate in the circuit, and identity wires
        (see ``num_qubits``) are not sent: Braket measures only the qubits a
        non-identity gate touches. ``BraketExecutor`` and ``MarqovDevice`` insert a ``'0'`` at
        each identity-wire position of the returned counts keys, since an
        untouched wire is always in state 0.

        Returns:
            Braket Circuit object ready for execution.
        """
        require_braket()
        # Declaring qubits 0..n-1 stops the converter from compacting labels.
        return qf.circuit_to_braket(self._without_identities(), translate=True)

    def to_braket_native(self) -> BraketCircuit:
        """Export the Rigetti Rx/Rz/CZ/XY basis preserving source qubit labels.

        No gate translation, wire compaction or idle-wire padding occurs. Rejects
        empty circuits, unsupported gates, invalid labels and nonfinite/symbolic
        parameters with ValueError. This does not certify hardware placement or
        device capability. XY parameters are converted from QuantumFlow turns
        to Braket radians; Rx/Rz parameters already use radians.
        """
        from marqov._braket_native import native_braket

        return native_braket(self._qf)

    def to_qiskit(self):
        """Convert to IBM Qiskit circuit.

        The circuit is built on one register named ``q``, as
        ``qiskit.QuantumCircuit(n)`` would, so repeated exports are identical.
        The register has ``num_qubits`` qubits and qubit ``i`` is ``q[i]``;
        identity wires are idle register qubits.

        Returns:
            Qiskit QuantumCircuit object.
        """
        require_qiskit()
        from qiskit import QuantumCircuit, QuantumRegister
        from quantumflow import xqiskit

        # Translation rebuilds the circuit on the touched qubits only, so
        # redeclare the full width before the converter sizes the register.
        translated = xqiskit.translate_to_qiskit(self._qf)
        if self._unnamed_qubits():
            translated = qf.Circuit(translated, qubits=list(range(self.num_qubits)))
        # The converter leaves the register unnamed, so Qiskit names it from a
        # process-global counter (q0, q1, ...); move the gates onto "q".
        exported = xqiskit.circuit_to_qiskit(translated)
        circuit = QuantumCircuit(QuantumRegister(exported.num_qubits, "q"))
        circuit.compose(exported, qubits=range(exported.num_qubits), inplace=True)
        return circuit

    def to_cirq(self):
        """Convert to Google Cirq circuit.

        Qubit ``i`` is ``cirq.LineQubit(i)``. A Cirq circuit has no register
        width, so each identity wire (see ``num_qubits``) is exported as a
        ``cirq.I`` operation; ``from_cirq`` drops those again.

        Returns:
            Cirq Circuit object.
        """
        require_cirq()
        return qf.transpile(self._padded_qf(), output_format="cirq")

    # QuantumFlow gate name -> Quil gate name. The fork's map spells two of
    # these wrong ("PhaseShift", "CHPHASE10"), which pyQuil cannot interpret.
    _QF_TO_QUIL: ClassVar[dict[str, str]] = {
        **{qf_name: quil_name for quil_name, qf_name in qf.xforest.QUIL_TO_QF.items()},
        "PhaseShift": "PHASE",
        "CPhase10": "CPHASE10",
    }

    def to_pyquil(self):
        """Convert to Rigetti PyQuil program.

        Gates outside the Quil-native set (for example Braket's ``V``, ``XY``
        or ``CY``) are first translated into Quil-native gates, so the program
        equals the circuit up to a global phase (Quil has no global-phase
        gate). Every parameter is exported as a float. Qubit ``i`` stays Quil
        qubit ``i``; labels are not compacted. A Quil program has no register
        width, and on QCS its labels are physical qubits, so no identity is
        exported (not even an ``I`` gate in the circuit) and no identity wire
        (see ``num_qubits``) is named.
        ``RigettiExecutor`` measures only the touched qubits and inserts a
        ``'0'`` at each identity-wire position of the counts keys.

        Returns:
            PyQuil Program object.

        Raises:
            ImportError: If PyQuil is not installed.
            NotImplementedError: If a translated gate has no Quil name.
            ValueError: If a gate parameter is unbound (symbolic) or not a
                real number.
        """
        try:
            from pyquil import Program
        except ImportError:
            raise ImportError(
                "PyQuil is required for Circuit.to_pyquil(). "
                "Install with: pip install marqov[pyquil]"
            )

        method = "Circuit.to_pyquil()"
        for index, op in enumerate(self._qf._elements):
            for param in op.params:
                self._bound_angle(param, op.name, index, method)

        # Translation leaves sympy expressions such as `pi/2` in parameters,
        # which pyQuil rejects, so cast them to floats.
        program = Program()
        for index, op in enumerate(qf.xforest.translate_to_pyquil(self._without_identities())):
            quil_name = self._QF_TO_QUIL.get(op.name)
            if quil_name is None:
                raise NotImplementedError(
                    f"{method}: gate {op.name!r} at position {index} has no Quil equivalent."
                )
            params = [self._bound_angle(param, op.name, index, method) for param in op.params]
            program.gate(quil_name, params, list(op.qubits))
        return program

    def to_pytket(self):
        """Convert to pytket Circuit.

        Built from ``to_qiskit()``, so it has ``num_qubits`` qubits and qubit
        ``i`` is ``q[i]``, identity wires included.

        Returns:
            pytket Circuit object.

        Raises:
            ImportError: If pytket is not installed.
            NotImplementedError: If the circuit contains an unsupported gate.
        """
        try:
            from pytket.extensions.qiskit import qiskit_to_tk
        except ImportError:
            raise ImportError(
                "pytket is required for Circuit.to_pytket(). "
                "Install with: pip install pytket pytket-qiskit"
            )

        qiskit_circuit = self.to_qiskit()

        try:
            return qiskit_to_tk(qiskit_circuit)
        except Exception as exc:
            raise NotImplementedError(f"Circuit.to_pytket(): conversion failed: {exc}") from exc

    def to_openqasm(self, version: int = 2) -> str:
        """Export circuit as an OpenQASM string.

        Built from ``to_qiskit()``: the register ``q`` is declared with
        ``num_qubits`` qubits and qubit ``i`` is ``q[i]``, identity wires
        included.

        Args:
            version: QASM version to export (2 or 3). Defaults to 2.

        Returns:
            OpenQASM string representation.

        Raises:
            ImportError: If qiskit is not installed.
            ValueError: If version is not 2 or 3.
        """
        try:
            from qiskit import qasm2, qasm3
        except ImportError:
            raise ImportError(
                "Qiskit is required for to_openqasm(). "
                "Install with: pip install marqov[openqasm]"
            )

        if version not in (2, 3):
            raise ValueError(f"Unsupported QASM version: {version}. Must be 2 or 3.")

        qiskit_circuit = self.to_qiskit()
        if version == 2:
            return qasm2.dumps(qiskit_circuit)
        return qasm3.dumps(qiskit_circuit)

    # QuantumFlow gate name -> PennyLane operation class name. Only the
    # canonical gate set; anything else is refused by to_pennylane().
    _QF_TO_PENNYLANE: ClassVar[dict[str, str]] = {
        "H": "Hadamard",
        "X": "PauliX",
        "Y": "PauliY",
        "Z": "PauliZ",
        "S": "S",
        "T": "T",
        "Rx": "RX",
        "Ry": "RY",
        "Rz": "RZ",
        "CNot": "CNOT",
        "CZ": "CZ",
        "Swap": "SWAP",
        "CCNot": "Toffoli",
        "CSwap": "CSWAP",
        # The importers keep an identity on the top wire to record the width.
        "I": "Identity",
    }

    def to_pennylane(self) -> QuantumScript:
        """Convert to a PennyLane ``QuantumScript`` of gate operations.

        A direct gate-by-gate export (no OpenQASM round trip), adapted from
        marqov-dev/marqov-sdk#38. This is the only place PennyLane export reads
        QuantumFlow internals. The canonical gates map one-to-one onto
        PennyLane operations with identical matrices (including phase), on
        the same integer wires. A script has no register width, so each
        identity wire (see ``num_qubits``) is a leading ``qml.Identity``;
        ``from_pennylane`` drops those again. An identity gate an importer kept
        on the top wire exports as ``qml.Identity`` in its place.

        The script carries no measurements and no shots: a ``Circuit`` is
        gate-only, and the executor decides what to measure (see
        ``LightningExecutor``).

        Returns:
            ``pennylane.tape.QuantumScript`` with only ``operations`` set.

        Raises:
            ImportError: If PennyLane is not installed.
            NotImplementedError: If the circuit contains a gate outside the
                canonical set.
            ValueError: If a rotation angle is unbound (symbolic) or not a
                real number.
        """
        try:
            import pennylane as qml  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError(
                "PennyLane is required for Circuit.to_pennylane(). "
                "Install with: pip install marqov[pennylane]"
            )

        operations = [qml.Identity(wires=qubit) for qubit in self._unnamed_qubits()]
        for index, op in enumerate(self._qf._elements):
            name = op.name
            if name not in self._QF_TO_PENNYLANE:
                raise NotImplementedError(
                    f"Circuit.to_pennylane(): unsupported gate '{name}' at position "
                    f"{index}. Supported: {', '.join(self._QF_TO_PENNYLANE)}."
                )
            gate = getattr(qml, self._QF_TO_PENNYLANE[name])
            wires = [int(q) for q in op.qubits]
            params = [self._bound_angle(p, name, index) for p in op.params]
            operations.append(gate(*params, wires=wires))

        return qml.tape.QuantumScript(operations)

    @staticmethod
    def _bound_angle(
        value: Any, gate: str, index: int, method: str = "Circuit.to_pennylane()"
    ) -> float:
        """Return a gate angle as a float, refusing unbound or non-real values."""
        try:
            numeric = complex(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{method}: gate '{gate}' at position {index} has an "
                f"unbound parameter {value!r}. Bind every angle to a number first."
            ) from exc
        if numeric.imag != 0:
            raise ValueError(
                f"{method}: gate '{gate}' at position {index} has a "
                f"non-real angle {value!r}."
            )
        return float(numeric.real)

    # Simulation

    def simulate(self) -> qf.State:
        """Run circuit on local simulator.

        The state covers qubits ``0..num_qubits-1``, identity wires included,
        with qubit 0 as the first (most significant) tensor axis.

        Returns:
            QuantumFlow State object with simulation results.
        """
        return self._wide_qf().run()

    # Import methods

    @classmethod
    def from_braket(cls, braket_circuit: BraketCircuit) -> Circuit:
        """Import from existing Braket circuit.

        Instruction-level controls and non-default powers are unsupported.
        Use explicit gates such as ``cnot`` or decompose modified instructions
        before importing; their modifiers would be lost by the converter.
        Terminal measurements (nothing after them touches the measured qubit)
        are skipped. A qubit that only a measurement touches gets no gate in
        the returned circuit, but it counts toward the width as an identity
        wire (see ``num_qubits``), as a measured qubit does in ``from_qiskit``.
        An identity
        (``i``) gate is dropped when another gate touches a higher index, and
        kept as an ``I`` gate otherwise so the width is kept. Result types (e.g.
        ``probability()``) are not imported: the returned circuit carries
        gates only.

        Args:
            braket_circuit: Braket Circuit to import.

        Returns:
            New Circuit instance.

        Raises:
            NotImplementedError: If an instruction has controls or a power
                other than one, or is a non-gate operator other than a
                terminal measurement (noise, compiler directives such as
                verbatim boxes). The message identifies its operator and
                index. A mid-circuit measurement raises with its qubits.
        """
        circuit = cls()
        require_braket()
        from braket import circuits as braket_circuits
        from braket.circuits.measure import Measure

        instructions = list(braket_circuit.instructions)
        gate_instructions = []
        measured: set[int] = set()
        # Validate the entire input before the converter can strip modifiers.
        for index, instruction in enumerate(instructions):
            if isinstance(instruction.operator, Measure):
                measured_qubits = {int(q) for q in instruction.target}
                if any(
                    measured_qubits & {int(q) for q in later.target}
                    for later in instructions[index + 1 :]
                ):
                    raise NotImplementedError(
                        f"Circuit.from_braket() does not support mid-circuit measurement "
                        f"(qubits {sorted(measured_qubits)}): a later instruction touches "
                        "these qubits, so dropping the measurement would silently change "
                        "what the circuit computes."
                    )
                measured |= measured_qubits
                continue
            if not isinstance(instruction.operator, braket_circuits.Gate):
                raise NotImplementedError(
                    f"Circuit.from_braket(): unsupported operator "
                    f"'{instruction.operator.name}' at index {index}. Only gates "
                    "and terminal measurements are supported."
                )
            if instruction.control or instruction.power != 1:
                raise NotImplementedError(
                    f"Circuit.from_braket(): unsupported modifiers for gate "
                    f"'{instruction.operator.name}' at index {index}: "
                    f"control={list(instruction.control)}, "
                    f"control_state={instruction.control_state}, "
                    f"power={instruction.power}. Use explicit supported gates "
                    "or decompose modified instructions before importing."
                )
            gate_instructions.append(instruction)
        circuit._qf = qf.braket_to_circuit(braket_circuits.Circuit(gate_instructions))
        circuit._drop_inner_identities()
        circuit._declare_at_least(max(measured, default=-1) + 1)
        return circuit

    # Qiskit gate name -> Circuit fluent method mapping.
    # Used by from_qiskit() to convert decomposed Qiskit circuits.
    _QISKIT_GATE_MAP: ClassVar[dict[str, str]] = {
        "h": "h",
        "x": "x",
        "y": "y",
        "z": "z",
        "s": "s",
        "t": "t",
        "rx": "rx",
        "ry": "ry",
        "rz": "rz",
        "cx": "cnot",
        "cz": "cz",
        "swap": "swap",
        "ccx": "ccx",
        "cswap": "cswap",
    }

    # Basis gates for Qiskit transpiler decomposition.
    _QISKIT_BASIS_GATES: ClassVar[list[str]] = list(_QISKIT_GATE_MAP.keys())

    # Gates that take rotation angle parameters.
    _ROTATION_GATES: ClassVar[set[str]] = {"rx", "ry", "rz"}

    # Non-gate instructions to skip silently. `measure` is handled separately
    # since it is only implicit (and thus safe to skip) when terminal; `reset`
    # and `delay` are never implicit and always raise (see
    # `_qiskit_measurement_is_terminal`).
    _SKIP_INSTRUCTIONS: ClassVar[set[str]] = {"barrier"}

    @classmethod
    def _qiskit_measurement_is_terminal(cls, data, index: int, qubit, clbit) -> bool:
        """Whether a measurement at ``data[index]`` is terminal.

        A measurement is terminal iff nothing after it touches its qubit and
        nothing after it reads its classical bit — the latter check catches
        classically-conditioned operations on a *different* qubit (e.g.
        teleportation's correction step), not just gates on the same qubit.
        Compiler-hint instructions (e.g. `barrier`) are skipped since they
        carry no computational meaning.
        """
        for later in data[index + 1 :]:
            if later.operation.name in cls._SKIP_INSTRUCTIONS:
                continue
            if qubit in later.qubits or clbit in later.clbits:
                return False
        return True

    @classmethod
    def from_qiskit(cls, qiskit_circuit) -> Circuit:
        """Import from a Qiskit QuantumCircuit.

        Unsupported gates are automatically decomposed into the supported
        basis set via Qiskit's transpiler. This covers any circuit built from
        Qiskit's standard gate set, but a circuit containing an opaque custom
        gate (no `_define`) makes the transpiler itself raise — that error is
        not caught here and propagates to the caller. An identity (``id``)
        gate is dropped when another gate touches a higher index (the wire
        stays in the width, see ``num_qubits``), and kept as an ``I`` gate
        otherwise so the width is kept.

        The imported circuit declares ``qiskit_circuit.num_qubits`` as its
        width, so qubits that no gate touches stay in ``num_qubits`` and in
        counts keys, including unused qubits at the end of the register.

        Requires Qiskit to be installed (``pip install marqov[qiskit]``).

        Args:
            qiskit_circuit: A Qiskit ``QuantumCircuit`` instance.

        Returns:
            New Circuit instance.

        Raises:
            ImportError: If Qiskit is not installed.
            TypeError: If the input is not a Qiskit QuantumCircuit.
            ValueError: If a gate cannot be mapped after decomposition, or if
                the circuit contains a mid-circuit measurement, a `reset`, or
                a `delay` — none of these are implicit under this SDK's
                gate-only circuit model, and only a terminal measurement
                (nothing after it touches its qubit or reads its classical
                bit) can be safely dropped.
            qiskit.transpiler.exceptions.TranspilerError: If the transpiler
                cannot decompose a gate (e.g. an opaque custom gate).
        """
        try:
            from qiskit import QuantumCircuit, transpile
        except ImportError:
            raise ImportError(
                "Qiskit is required for Circuit.from_qiskit(). "
                "Install with: pip install marqov[qiskit]"
            )

        if not isinstance(qiskit_circuit, QuantumCircuit):
            raise TypeError(
                f"Expected a Qiskit QuantumCircuit, got {type(qiskit_circuit).__name__}"
            )

        # Decompose to our supported basis gate set.
        # `id` stays in the basis so it is imported as an identity rather than
        # being decomposed into an Rx(0) gate.
        decomposed = transpile(
            qiskit_circuit,
            basis_gates=[*cls._QISKIT_BASIS_GATES, "id"],
            optimization_level=0,
        )

        circuit = cls(num_qubits=qiskit_circuit.num_qubits)

        for index, instruction in enumerate(decomposed.data):
            name = instruction.operation.name

            if name in cls._SKIP_INSTRUCTIONS:
                continue

            if name == "measure":
                qubit = instruction.qubits[0]
                clbit = instruction.clbits[0]
                if cls._qiskit_measurement_is_terminal(decomposed.data, index, qubit, clbit):
                    continue
                raise ValueError(
                    f"Circuit.from_qiskit() does not support mid-circuit measurement "
                    f"(qubit {decomposed.find_bit(qubit).index}): a later instruction "
                    "touches this qubit or reads its classical bit, so dropping the "
                    "measurement would silently change what the circuit computes."
                )

            if name in ("reset", "delay"):
                qubit = instruction.qubits[0]
                raise ValueError(
                    f"Circuit.from_qiskit() does not support '{name}' "
                    f"(qubit {decomposed.find_bit(qubit).index}): it is never implicit "
                    "under this SDK's gate-only circuit model."
                )

            if name == "id":
                circuit._qf += qf.I(decomposed.find_bit(instruction.qubits[0]).index)
                continue

            if name not in cls._QISKIT_GATE_MAP:
                raise ValueError(
                    f"Unsupported gate '{name}' after decomposition. "
                    f"Supported gates: {', '.join(sorted(cls._QISKIT_GATE_MAP))}"
                )

            qubits = [decomposed.find_bit(q).index for q in instruction.qubits]
            method_name = cls._QISKIT_GATE_MAP[name]

            if name in cls._ROTATION_GATES:
                angle = float(instruction.operation.params[0])
                getattr(circuit, method_name)(angle, qubits[0])
            else:
                # Splat handles 1-, 2-, and 3-qubit gates uniformly.
                getattr(circuit, method_name)(*qubits)

        circuit._drop_inner_identities()
        return circuit

    @classmethod
    def _flatten_cirq_operations(cls, operations) -> list:
        """Flatten operations exactly as the mapping pass will consume them.

        Unrolls `CircuitOperation` subcircuits and decomposes unmappable
        gates recursively, without mutating a real `Circuit` (a throwaway
        instance absorbs `_map_cirq_operation`'s side effects). This must run
        before terminal-measurement detection so "what comes after a
        measurement" is checked against the same flat sequence the mapping
        pass sees — otherwise a measurement nested in a subcircuit, with
        nothing following it, would be invisible to that check and wrongly
        treated as mid-circuit.

        Measurement, wait/delay, and reset gates are kept as opaque leaves:
        measurement and reset must be handled by the explicit policy checks
        below rather than falling into the generic "unsupported gate" path
        by accident, and `decompose_once` on a `WaitGate` returns an empty
        list, not `None`, which would otherwise make it silently disappear
        during flattening.
        """
        import cirq

        scratch = cls()
        flat: list = []

        def _walk(ops) -> None:
            for op in ops:
                if isinstance(op.gate, (cirq.MeasurementGate, cirq.WaitGate, cirq.ResetChannel)):
                    flat.append(op)
                    continue
                if cls._map_cirq_operation(op, scratch):
                    flat.append(op)
                    continue
                decomposed = cirq.decompose_once(op, default=None)
                if decomposed is not None:
                    _walk(decomposed)
                    continue
                flat.append(op)

        _walk(operations)
        return flat

    @classmethod
    def _cirq_terminal_measurement_indices(cls, operations: list) -> set[int]:
        """Return the index of each measurement operation that is terminal.

        A measurement is terminal iff nothing after it touches its qubits and
        nothing after it is classically controlled on its key — the latter
        check catches conditioning on a *different* qubit (e.g.
        teleportation's correction step), not just gates on the same qubit.

        Tracked by position, not `id()`: a repeated `CircuitOperation`
        (`repetitions > 1`) decomposes to the *same* operation object for
        every repetition, so `id()`-based tracking would make an early,
        genuinely mid-circuit repetition match the terminal id of the last
        one — silently reintroducing the bug this check exists to catch.
        """
        import cirq

        terminal_indices = set()
        for index, op in enumerate(operations):
            if not isinstance(op.gate, cirq.MeasurementGate):
                continue

            qubits = set(op.qubits)
            key = op.gate.key
            is_terminal = True
            for later in operations[index + 1 :]:
                if isinstance(later.gate, cirq.IdentityGate):
                    continue  # An identity after a measurement changes nothing.
                if qubits & set(later.qubits):
                    is_terminal = False
                    break
                if any(key in cond.keys for cond in later.classical_controls):
                    is_terminal = False
                    break
            if is_terminal:
                terminal_indices.add(index)
        return terminal_indices

    @classmethod
    def _map_cirq_operation(cls, op, circuit: Circuit) -> bool:
        """Try to map a single Cirq operation to a Circuit method.

        Args:
            op: A Cirq Operation.
            circuit: The Circuit instance to append the gate to.

        Returns:
            True if the operation was mapped, False if unrecognised.
        """
        import math

        import cirq

        gate = op.gate
        if gate is None:
            return False

        qubits = [q.x for q in op.qubits]

        # Identity: kept here, then dropped below the largest other index.
        if isinstance(gate, cirq.IdentityGate):
            for qubit in qubits:
                circuit._qf += qf.I(qubit)
            return True

        # Single-qubit fixed gates.
        if isinstance(gate, cirq.HPowGate) and gate.exponent == 1:
            circuit.h(qubits[0])
            return True

        # Power gates — map full-turn to named gate, fractional to rotation.
        for pow_cls, full_method, rot_method in (
            (cirq.XPowGate, "x", "rx"),
            (cirq.YPowGate, "y", "ry"),
            (cirq.ZPowGate, "z", "rz"),
        ):
            if isinstance(gate, pow_cls):
                exp = gate.exponent
                if exp == 1:
                    getattr(circuit, full_method)(qubits[0])
                elif isinstance(gate, cirq.ZPowGate) and exp == 0.5:
                    circuit.s(qubits[0])
                elif isinstance(gate, cirq.ZPowGate) and exp == 0.25:
                    circuit.t(qubits[0])
                else:
                    getattr(circuit, rot_method)(math.pi * exp, qubits[0])
                return True

        # Two-qubit gates — only map full-exponent versions.
        if isinstance(gate, cirq.CXPowGate) and gate.exponent == 1:
            circuit.cnot(qubits[0], qubits[1])
            return True
        if isinstance(gate, cirq.CZPowGate) and gate.exponent == 1:
            circuit.cz(qubits[0], qubits[1])
            return True
        if isinstance(gate, cirq.SwapPowGate) and gate.exponent == 1:
            circuit.swap(qubits[0], qubits[1])
            return True

        # Three-qubit gates. CSwapGate is not an EigenGate, so it has no
        # exponent to check; CCXPowGate does, so only map the full-turn case.
        if isinstance(gate, cirq.CCXPowGate) and gate.exponent == 1:
            circuit.ccx(qubits[0], qubits[1], qubits[2])
            return True
        if isinstance(gate, cirq.CSwapGate):
            circuit.cswap(qubits[0], qubits[1], qubits[2])
            return True

        return False

    @classmethod
    def from_cirq(cls, cirq_circuit) -> Circuit:
        """Import from a Cirq Circuit.

        Known gates are mapped directly. Unsupported gates are automatically
        decomposed via ``cirq.decompose()`` until they resolve to gates we
        can map. If decomposition fails, a ``ValueError`` is raised and the
        gate type is reported to Sentry for observability. An identity gate
        is dropped when another gate touches a higher index (the wire stays in
        the width, see ``num_qubits``), and kept as an ``I`` gate otherwise.
        A terminal measurement is skipped, but the qubits it measures count
        toward the width.

        Requires Cirq to be installed (``pip install marqov[cirq]``).

        Only ``cirq.LineQubit`` circuits are accepted. For ``GridQubit`` or
        ``NamedQubit`` circuits, convert to ``LineQubit`` first.

        Args:
            cirq_circuit: A Cirq ``Circuit`` instance using ``LineQubit`` qubits.

        Returns:
            New Circuit instance.

        Raises:
            ImportError: If Cirq is not installed.
            TypeError: If the input is not a Cirq Circuit or uses non-LineQubit qubits.
            ValueError: If a gate cannot be mapped after decomposition, or if
                the circuit contains a mid-circuit measurement, a `reset`, or
                a `wait`/delay — none of these are implicit under this SDK's
                gate-only circuit model, and only a terminal measurement
                (nothing after it touches its qubits or is classically
                controlled on its key) can be safely dropped.
        """
        try:
            import cirq
        except ImportError:
            raise ImportError(
                "Cirq is required for Circuit.from_cirq(). "
                "Install with: pip install marqov[cirq]"
            )

        if not isinstance(cirq_circuit, cirq.Circuit):
            raise TypeError(
                f"Expected a Cirq Circuit, got {type(cirq_circuit).__name__}"
            )

        # Validate qubit types — only LineQubit is supported.
        for qubit in cirq_circuit.all_qubits():
            if not isinstance(qubit, cirq.LineQubit):
                raise TypeError(
                    f"Circuit.from_cirq() requires LineQubit qubits, but found "
                    f"{type(qubit).__name__}. Convert your circuit to use "
                    f"cirq.LineQubit before calling from_cirq()."
                )

        circuit = cls()
        flat_operations = cls._flatten_cirq_operations(list(cirq_circuit.all_operations()))
        terminal_measurement_indices = cls._cirq_terminal_measurement_indices(flat_operations)

        for index, op in enumerate(flat_operations):
            if isinstance(op.gate, cirq.MeasurementGate):
                if index in terminal_measurement_indices:
                    # A measured qubit counts toward the width.
                    circuit._declare_at_least(max(q.x for q in op.qubits) + 1)
                    continue
                raise ValueError(
                    f"Circuit.from_cirq() does not support mid-circuit measurement "
                    f"(qubits {[q.x for q in op.qubits]}): a later operation touches "
                    "these qubits or is classically controlled on this measurement's "
                    "key, so dropping it would silently change what the circuit computes."
                )

            if isinstance(op.gate, cirq.WaitGate):
                raise ValueError(  # noqa: TRY004 - an unsupported operation, not a wrong argument type
                    f"Circuit.from_cirq() does not support 'wait'/delay "
                    f"(qubits {[q.x for q in op.qubits]}): it is never implicit "
                    "under this SDK's gate-only circuit model."
                )

            if isinstance(op.gate, cirq.ResetChannel):
                raise ValueError(  # noqa: TRY004 - an unsupported operation, not a wrong argument type
                    f"Circuit.from_cirq() does not support 'reset' "
                    f"(qubits {[q.x for q in op.qubits]}): it is never implicit "
                    "under this SDK's gate-only circuit model."
                )

            if cls._map_cirq_operation(op, circuit):
                continue

            # Leaf op that survived flattening unmapped and undecomposable.
            gate_type = type(op.gate).__name__ if op.gate else type(op).__name__
            try:
                import sentry_sdk
                sentry_sdk.capture_message(
                    f"Circuit.from_cirq(): unmappable gate '{gate_type}'",
                    level="warning",
                )
            except ImportError:
                pass

            raise ValueError(
                f"Unsupported Cirq gate '{gate_type}' could not be decomposed. "
                f"Decompose it manually before calling from_cirq(), or file an "
                f"issue at https://github.com/marqov-dev/marqov-sdk/issues"
            )

        circuit._drop_inner_identities()
        return circuit

    # PennyLane gate name -> Circuit fluent method mapping.
    _PENNYLANE_GATE_MAP: ClassVar[dict[str, str]] = {
        "Hadamard": "h",
        "PauliX": "x",
        "PauliY": "y",
        "PauliZ": "z",
        "S": "s",
        "T": "t",
        "RX": "rx",
        "RY": "ry",
        "RZ": "rz",
        "CNOT": "cnot",
        "CZ": "cz",
        "SWAP": "swap",
        "Toffoli": "ccx",
        "CSWAP": "cswap",
    }

    _PENNYLANE_ROTATION_GATES: ClassVar[set[str]] = {"RX", "RY", "RZ"}

    _PENNYLANE_SKIP: ClassVar[set[str]] = {"Barrier"}

    @classmethod
    def from_pennylane(cls, tape) -> Circuit:
        """Import from a PennyLane QuantumTape or QuantumScript.

        Known gates are mapped directly. Unsupported gates are automatically
        decomposed via ``op.decomposition()`` until they resolve to gates we
        can map. If decomposition fails, a ``ValueError`` is raised and the
        gate type is reported to Sentry for observability. ``Identity`` is
        dropped when another gate touches a higher wire (the wire stays in the
        width, see ``num_qubits``), and kept as an ``I`` gate otherwise.

        Requires PennyLane to be installed (``pip install marqov[pennylane]``).

        Only integer wires (including NumPy integers, excluding booleans) are
        accepted. For string wires, remap to integers before calling this method.

        Args:
            tape: A PennyLane ``QuantumTape`` or ``QuantumScript`` instance.

        Returns:
            New Circuit instance.

        Raises:
            ImportError: If PennyLane is not installed.
            TypeError: If the input is not a QuantumScript or uses non-integer wires.
            ValueError: If a gate cannot be mapped after decomposition.
        """
        try:
            import pennylane as qml
        except ImportError:
            raise ImportError(
                "PennyLane is required for Circuit.from_pennylane(). "
                "Install with: pip install marqov[pennylane]"
            )

        if not isinstance(tape, qml.tape.QuantumScript):
            raise TypeError(
                f"Expected a PennyLane QuantumTape or QuantumScript, "
                f"got {type(tape).__name__}"
            )

        # Validate wire types — only integer wires are supported.
        for wire in tape.wires:
            if isinstance(wire, bool) or not isinstance(wire, Integral):
                raise TypeError(
                    f"Circuit.from_pennylane() requires integer wires, but found "
                    f"{type(wire).__name__} wire '{wire}'. Remap your tape to use "
                    f"integer wires before calling from_pennylane()."
                )

        circuit = cls()

        def _process_operations(operations) -> None:
            """Map operations, decomposing unknowns recursively."""
            for op in operations:
                name = op.name

                if name in cls._PENNYLANE_SKIP:
                    continue

                wires = [int(wire) for wire in op.wires]

                if name == "Identity":
                    for wire in wires:
                        circuit._qf += qf.I(wire)
                    continue

                if name in cls._PENNYLANE_GATE_MAP:
                    method_name = cls._PENNYLANE_GATE_MAP[name]
                    if name in cls._PENNYLANE_ROTATION_GATES:
                        angle = float(op.parameters[0])
                        getattr(circuit, method_name)(angle, wires[0])
                    else:
                        # Splat handles 1-, 2-, and 3-wire gates uniformly.
                        getattr(circuit, method_name)(*wires)
                    continue

                # Unknown gate — try decomposing.
                try:
                    decomposed = op.decomposition()
                except qml.operation.DecompositionUndefinedError:
                    pass
                else:
                    # Errors in a child operation belong to that child, not
                    # to the outer operation whose decomposition succeeded.
                    _process_operations(decomposed)
                    continue

                # Decomposition failed — log to Sentry and raise.
                try:
                    import sentry_sdk
                    sentry_sdk.capture_message(
                        f"Circuit.from_pennylane(): unmappable gate '{name}'",
                        level="warning",
                    )
                except ImportError:
                    pass

                raise ValueError(
                    f"Unsupported PennyLane gate '{name}' could not be decomposed. "
                    f"Decompose it manually before calling from_pennylane(), or file "
                    f"an issue at https://github.com/marqov-dev/marqov-sdk/issues"
                )

        # tape.operations excludes measurements — no skip logic needed.
        _process_operations(tape.operations)
        circuit._drop_inner_identities()
        return circuit

    # PyQuil gate name -> Circuit fluent method mapping.
    _PYQUIL_GATE_MAP: ClassVar[dict[str, str]] = {
        "H": "h",
        "X": "x",
        "Y": "y",
        "Z": "z",
        "S": "s",
        "T": "t",
        "RX": "rx",
        "RY": "ry",
        "RZ": "rz",
        "CNOT": "cnot",
        "CX": "cnot",
        "CZ": "cz",
        "SWAP": "swap",
        "CCNOT": "ccx",
        "CSWAP": "cswap",
    }

    _PYQUIL_ROTATION_GATES: ClassVar[set[str]] = {"RX", "RY", "RZ"}

    # Classical declarations do not affect the unitary circuit representation
    # imported by this SDK. `Measurement` is handled separately since it is
    # only implicit (and thus safe to skip) when terminal. `Reset` and
    # `Delay` are deliberately absent from this set: neither is a `Gate` nor
    # in the skip set, so they fall through to the generic "unsupported
    # instruction" `NotImplementedError` below — always raising, since
    # neither is ever implicit.
    _PYQUIL_SKIP_INSTRUCTIONS: ClassVar[set[str]] = {"Declare", "Halt", "Pragma"}

    @classmethod
    def _pyquil_measurement_is_terminal(cls, instructions: list, index: int, qubits: set[int]) -> bool:
        """Whether a Measurement at ``instructions[index]`` is terminal.

        Terminal iff nothing after it touches the measured qubit. (Any
        classical control-flow reading the measured bit already raises
        `NotImplementedError` on its own, as an unrecognized instruction type,
        before this check would even matter.)
        """
        for later in instructions[index + 1 :]:
            get_qubit_indices = getattr(later, "get_qubit_indices", None)
            if get_qubit_indices is not None and qubits & set(get_qubit_indices()):
                return False
        return True

    @classmethod
    def _pyquil_float_param(cls, value) -> float:
        """Return a real-valued PyQuil gate parameter."""
        try:
            numeric = complex(value)
        except (TypeError, ValueError) as exc:
            raise NotImplementedError(
                "Circuit.from_pyquil() only supports numeric real-valued "
                "rotation parameters."
            ) from exc

        if abs(numeric.imag) > 1e-12:
            raise NotImplementedError(
                "Circuit.from_pyquil() only supports real-valued rotation parameters."
            )
        return float(numeric.real)

    @classmethod
    def _try_consume_swap_from_cnots(cls, instructions: list, index: int) -> tuple[int, int, int] | None:
        """Detect a three-CNOT SWAP decomposition and return (q0, q1, consumed)."""
        if index + 2 >= len(instructions):
            return None

        gates = instructions[index : index + 3]
        try:
            from pyquil.quilbase import Gate
        except ImportError:
            return None

        if not all(isinstance(gate, Gate) for gate in gates):
            return None

        names = [gate.name.upper() for gate in gates]
        if names != ["CNOT", "CNOT", "CNOT"]:
            return None

        q0, q1 = gates[0].get_qubit_indices()
        if (
            gates[1].get_qubit_indices() == [q1, q0]
            and gates[2].get_qubit_indices() == [q0, q1]
        ):
            return q0, q1, 3

        return None

    @classmethod
    def from_pyquil(cls, program: PyQuilProgram) -> Circuit:
        """Import from a PyQuil Program.

        Known gates in the Marqov canonical gate set are mapped directly.
        SWAP is accepted either as a native ``SWAP`` instruction or as the
        standard three-``CNOT`` decomposition. Classical declarations and
        terminal measurements (nothing after them touches the measured qubit)
        are skipped, but a measured qubit counts toward the width (see
        ``num_qubits``). An ``I`` gate is dropped when another gate touches a
        higher qubit, and kept otherwise so the width is kept. Gate modifiers (including ``DAGGER``, ``CONTROLLED`` and
        ``FORKED``), Quil-native gates outside the canonical set, and mid-circuit
        measurements raise ``NotImplementedError`` so callers can decompose
        them explicitly before importing. Modifiers are checked before the
        three-CNOT SWAP shortcut to avoid silently losing their semantics.

        Requires PyQuil to be installed (``pip install marqov[pyquil]``).

        Args:
            program: A PyQuil ``Program`` instance.

        Returns:
            New Circuit instance.

        Raises:
            ImportError: If PyQuil is not installed.
            TypeError: If the input is not a PyQuil Program or uses non-integer qubits.
            NotImplementedError: If a Quil instruction cannot be mapped.
        """
        try:
            from pyquil import Program
            from pyquil.quilbase import Gate, Measurement
        except ImportError:
            raise ImportError(
                "PyQuil is required for Circuit.from_pyquil(). "
                "Install with: pip install marqov[pyquil]"
            )

        if not isinstance(program, Program):
            raise TypeError(f"Expected a PyQuil Program, got {type(program).__name__}")

        circuit = cls()
        instructions = list(program.instructions)
        # Preflight before any mapping or three-CNOT SWAP recognition.
        for index, instruction in enumerate(instructions):
            if isinstance(instruction, Gate) and instruction.modifiers:
                raise NotImplementedError(
                    f"Circuit.from_pyquil(): unsupported modifiers "
                    f"{list(instruction.modifiers)} for gate '{instruction.name}' "
                    f"at index {index}. Decompose modified instructions "
                    "before importing."
                )
        index = 0

        while index < len(instructions):
            swap_match = cls._try_consume_swap_from_cnots(instructions, index)
            if swap_match is not None:
                q0, q1, consumed = swap_match
                circuit.swap(q0, q1)
                index += consumed
                continue

            instruction = instructions[index]
            this_index = index
            index += 1

            if not isinstance(instruction, Gate):
                if isinstance(instruction, Measurement):
                    measured_qubits = set(instruction.get_qubit_indices())
                    if cls._pyquil_measurement_is_terminal(instructions, this_index, measured_qubits):
                        # A measured qubit counts toward the width.
                        circuit._declare_at_least(max(measured_qubits) + 1)
                        continue
                    raise NotImplementedError(
                        f"Circuit.from_pyquil() does not support mid-circuit measurement "
                        f"(qubits {sorted(measured_qubits)}): a later instruction touches "
                        "these qubits, so dropping the measurement would silently change "
                        "what the circuit computes."
                    )

                instruction_type = type(instruction).__name__
                if instruction_type in cls._PYQUIL_SKIP_INSTRUCTIONS:
                    continue
                raise NotImplementedError(
                    f"Unsupported PyQuil instruction '{instruction_type}'. "
                    "Only canonical gates plus declarations and measurements are supported."
                )

            name = instruction.name.upper()
            if name == "I":
                circuit._qf += qf.I(instruction.get_qubit_indices()[0])
                continue
            if name not in cls._PYQUIL_GATE_MAP:
                raise NotImplementedError(
                    f"Unsupported PyQuil gate '{name}'. Supported gates: "
                    f"{', '.join(sorted(cls._PYQUIL_GATE_MAP))}"
                )

            qubits = list(instruction.get_qubit_indices())
            method_name = cls._PYQUIL_GATE_MAP[name]

            if name in cls._PYQUIL_ROTATION_GATES:
                angle = cls._pyquil_float_param(instruction.params[0])
                getattr(circuit, method_name)(angle, qubits[0])
            else:
                getattr(circuit, method_name)(*qubits)

        circuit._drop_inner_identities()
        return circuit

    @classmethod
    def from_openqasm(cls, qasm_string: str) -> Circuit:
        """Import a circuit from an OpenQASM 2.0 or 3.0 string.

        Auto-detects the QASM version from the header and parses via Qiskit,
        then imports with ``from_qiskit``, which handles a QASM 2 ``id`` gate
        as an identity. Qiskit's QASM 3 reader turns ``id`` into a ``U`` gate,
        which is decomposed instead. The program's declared qubits set the
        width, as in ``from_qiskit``: ``qreg q[6];`` imports six qubits wide
        even if no gate touches the upper ones.

        Args:
            qasm_string: OpenQASM program string.

        Returns:
            New Circuit instance.

        Raises:
            ImportError: If qiskit is not installed.
            ValueError: If the QASM string cannot be parsed.
        """
        try:
            from qiskit import qasm2, qasm3
        except ImportError:
            raise ImportError(
                "Qiskit is required for Circuit.from_openqasm(). "
                "Install with: pip install marqov[openqasm]"
            )

        stripped = qasm_string.strip()
        # Inspect only the header after leading whitespace/comments. Keep the
        # original program intact so strings and parser locations are preserved.
        header_start = 0
        while header_start < len(stripped):
            if stripped[header_start].isspace():
                header_start += 1
            elif stripped.startswith("//", header_start):
                end = stripped.find("\n", header_start + 2)
                header_start = len(stripped) if end == -1 else end + 1
            elif stripped.startswith("/*", header_start):
                end = stripped.find("*/", header_start + 2)
                if end == -1:
                    break  # Let the parser report the unterminated comment.
                header_start = end + 2
            else:
                break
        header = re.match(r"OPENQASM\s+(\d+)\b", stripped[header_start:])
        version = 3 if header is not None and header.group(1) == "3" else 2
        try:
            if version == 3:
                qiskit_circuit = qasm3.loads(stripped)
            else:
                # Qiskit's QASM 2 exporter writes gates such as `swap` as if
                # qelib1.inc defined them; the legacy set lets us read them back.
                qiskit_circuit = qasm2.loads(
                    stripped, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS
                )
        except ImportError:
            # Missing optional parser dependencies are installation errors.
            raise
        except Exception as exc:
            raise ValueError(f"Could not parse OpenQASM {version}: {exc}") from exc

        return cls.from_qiskit(qiskit_circuit)

    # Serialization methods

    def to_dict(self) -> dict:
        """Serialize circuit to a dictionary.

        The dictionary contains the gate sequence for reconstruction. Not used
        by Temporal activities today — those serialize `Circuit` (and
        everything else) opaquely via cloudpickle, not through this method
        (see `marqov/workflows/activity.py`). This is a plain gate-sequence
        dump for callers who want a JSON-friendly representation. NumPy
        integers and float16/float32/float64 scalars in parameters or qubit
        labels become Python int/float values without changing the circuit.
        Symbolic and extended-precision values remain in memory and are not
        guaranteed to be JSON-serializable. Matrix-bearing gates are not
        losslessly represented by this gate-sequence format.

        A ``"num_qubits"`` key holds the declared width, and is present only
        when that width is larger than the gates alone imply. Every other
        circuit serializes to ``{"gates": [...]}`` alone.

        Returns:
            Dictionary representation of the circuit.
        """
        gates = []
        for op in self._qf._elements:
            gate_name = op.name
            qubits = [_json_numeric_scalar(qubit) for qubit in op.qubits]
            params = (
                [_json_numeric_scalar(param) for param in op.params]
                if hasattr(op, "params") and op.params else []
            )
            gates.append({
                "gate": gate_name,
                "qubits": qubits,
                "params": params,
            })
        data: dict = {"gates": gates}
        # Written only when it adds information: a declared width the gates
        # already reach leaves the dictionary exactly as it was before.
        declared = getattr(self, "_declared_width", None)
        if declared is not None and declared > self._inferred_width():
            data["num_qubits"] = declared
        return data

    # Explicit constructors for the gate records emitted by the importers.
    # Do not resolve arbitrary attributes from serialized input. UnitaryGate,
    # for example, loses its matrix in to_dict() and cannot be reconstructed.
    _DICT_GATE_MAP: ClassVar[dict[str, type[qf.StdGate]]] = {
        "CCNot": qf.CCNot,
        "CNot": qf.CNot,
        "CPhase": qf.CPhase,
        "CPhase00": qf.CPhase00,
        "CPhase01": qf.CPhase01,
        "CPhase10": qf.CPhase10,
        "CSwap": qf.CSwap,
        "CY": qf.CY,
        "CZ": qf.CZ,
        "H": qf.H,
        "I": qf.I,
        "ISwap": qf.ISwap,
        "PSwap": qf.PSwap,
        "PhaseShift": qf.PhaseShift,
        "Rx": qf.Rx,
        "Ry": qf.Ry,
        "Rz": qf.Rz,
        "S": qf.S,
        "S_H": qf.S_H,
        "Swap": qf.Swap,
        "T": qf.T,
        "T_H": qf.T_H,
        "V": qf.V,
        "V_H": qf.V_H,
        "X": qf.X,
        "XX": qf.XX,
        "XY": qf.XY,
        "Y": qf.Y,
        "YY": qf.YY,
        "Z": qf.Z,
        "ZZ": qf.ZZ,
    }

    def _append_serialized_gate(self, gate_data: dict, index: int) -> None:
        """Restore a gate using QuantumFlow's own parameter conventions."""
        name = gate_data["gate"]
        constructor = self._DICT_GATE_MAP.get(name)
        if constructor is None:
            raise ValueError(
                f"Circuit.from_dict(): unsupported gate '{name}' at index {index}"
            )
        qubits = gate_data["qubits"]
        params = gate_data.get("params", [])
        expected_qubits = constructor.cv_qubit_nb
        expected_params = len(constructor.cv_args)
        if len(qubits) != expected_qubits or len(params) != expected_params:
            raise ValueError(
                f"Circuit.from_dict(): gate '{name}' at index {index} expects "
                f"{expected_qubits} qubits and {expected_params} parameters, got "
                f"{len(qubits)} qubits and {len(params)} parameters"
            )
        # XX/YY/ZZ records already contain QuantumFlow's angle/pi value.
        # Preserve parameters verbatim, including supported symbolic values.
        _require_distinct(*qubits)
        self._qf += constructor(*params, *qubits)

    @classmethod
    def from_dict(cls, data: dict) -> Circuit:
        """Reconstruct a circuit from the gate records produced by to_dict().

        Restores standard gates supported by the importers without changing
        their parameter conventions or the dictionary schema, and the declared
        width from an optional ``"num_qubits"`` key. Unknown gates
        raise rather than disappearing. In particular, UnitaryGate cannot be
        restored because its matrix is absent from the serialized record.
        Parameters are preserved in memory; symbolic values are not converted
        to floats or guaranteed to be JSON-serializable.

        Args:
            data: Dictionary from to_dict().

        Returns:
            Reconstructed Circuit instance.

        Raises:
            ValueError: If a gate is unsupported or its qubit/parameter counts
                do not match its constructor (the message identifies the gate
                and its zero-based index), or if ``"num_qubits"`` is neither
                a nonnegative integer nor ``None``. A missing or ``None``
                value declares no width, so the width is inferred.
        """
        circuit = cls(num_qubits=data.get("num_qubits"))
        for index, gate_data in enumerate(data.get("gates", [])):
            circuit._append_serialized_gate(gate_data, index)
        return circuit

    # Utility methods

    @property
    def num_qubits(self) -> int:
        """Return the circuit width: the largest qubit index touched, plus one.

        A declared width (``Circuit(num_qubits=n)``, or a Qiskit or OpenQASM
        import) is a floor: the width is whichever of the two is larger, so a
        gate above the declared width widens the circuit.

        Indices below the width that no gate touches are identity wires and
        still count, so ``Circuit().x(2).num_qubits == 3``. A circuit with no
        gates has width 0 unless a width is declared
        (``Circuit(num_qubits=6).num_qubits == 6``). An identity gate counts toward the width, but a
        wire it alone touches is an identity wire too. Counts keys from ``LocalExecutor`` have this many
        characters, with qubit 0 the leftmost: ``Circuit().x(2)`` yields
        ``{"001": shots}``.

        Raises:
            ValueError: If a qubit label is not a nonnegative integer.
        """
        # getattr: a Circuit pickled before the field existed has no attribute.
        return max(self._inferred_width(), getattr(self, "_declared_width", None) or 0)

    def _declare_at_least(self, width: int) -> None:
        """Raise the declared width to ``width`` if it is lower."""
        if width > (getattr(self, "_declared_width", None) or 0):
            self._declared_width = width

    @staticmethod
    def _validated_qubit_label(qubit: object) -> int:
        """Return ``qubit`` as an int, or raise the documented label error."""
        if isinstance(qubit, (bool, np.bool_)) or not isinstance(qubit, Integral) or qubit < 0:
            raise ValueError(
                f"Circuit qubit labels must be nonnegative integers, got {qubit!r}"
            )
        return int(qubit)

    def _inferred_width(self) -> int:
        """Return the width the gates alone imply: the largest index touched, plus one."""
        width = 0
        for op in self._qf:
            for qubit in op.qubits:
                width = max(width, self._validated_qubit_label(qubit) + 1)
        for qubit in self._qf.qubits:
            width = max(width, self._validated_qubit_label(qubit) + 1)
        return width

    def _drop_inner_identities(self) -> None:
        """Drop imported identity gates on wires below the largest other index.

        Such a wire stays in the width as an identity wire, so dropping the
        gate loses nothing. An identity above every other gate is the only
        record of its wire and is kept, so the imported width is kept.
        """
        others = [int(q) for op in self._qf if not isinstance(op, qf.I) for q in op.qubits]
        top = max(others, default=-1)
        kept = [
            op for op in self._qf
            if not isinstance(op, qf.I) or any(int(q) > top for q in op.qubits)
        ]
        if len(kept) != len(self._qf):
            self._qf = qf.Circuit(kept)

    def _idle_qubits(self) -> list[int]:
        """Return the identity wires: indices below the width that only identities touch.

        A wire whose only gates are identities is in state 0 as surely as an
        untouched one, so it is an identity wire too.
        """
        width = self.num_qubits
        touched = {int(q) for op in self._qf if not isinstance(op, qf.I) for q in op.qubits}
        return [qubit for qubit in range(width) if qubit not in touched]

    def _unnamed_qubits(self) -> list[int]:
        """Return the indices below the width that no operation names at all."""
        width = self.num_qubits
        named = {int(qubit) for qubit in self._qf.qubits}
        return [qubit for qubit in range(width) if qubit not in named]

    def _wide_qf(self) -> qf.Circuit:
        """Return the QuantumFlow circuit declared on qubits ``0..num_qubits-1``."""
        if not self._unnamed_qubits():
            return self._qf
        return qf.Circuit(self._qf._elements, qubits=list(range(self.num_qubits)))

    def _without_identities(self) -> qf.Circuit:
        """Return the circuit without identity gates, declared on ``0..num_qubits-1``.

        For providers that are sent no identity (Braket, Quil): identity wires
        are restored in the counts keys instead.
        """
        ops = [op for op in self._qf if not isinstance(op, qf.I)]
        if len(ops) == len(self._qf) and not self._unnamed_qubits():
            return self._qf
        return qf.Circuit(ops, qubits=list(range(self.num_qubits)))

    def _padded_qf(self) -> qf.Circuit:
        """Return the circuit with an explicit identity gate on each unnamed wire.

        For Cirq, which has no register-width declaration, an idle wire
        exists only if an operation names it (PennyLane pads separately).
        Braket and Quil are not padded, see ``to_braket`` and ``to_pyquil``.
        """
        unnamed = self._unnamed_qubits()
        if not unnamed:
            return self._qf
        return qf.Circuit([qf.I(qubit) for qubit in unnamed] + list(self._qf._elements))

    def __repr__(self) -> str:
        """Return string representation."""
        return f"Circuit(qubits={self.num_qubits}, gates={len(self._qf)})"


# Convenience constructors


def bell_state() -> Circuit:
    """Create a Bell state circuit (|00⟩ + |11⟩)/√2.

    Returns:
        Circuit that creates a Bell state.
    """
    return Circuit().h(0).cnot(0, 1)


def ghz_state(num_qubits: int) -> Circuit:
    """Create a GHZ state circuit.

    Args:
        num_qubits: Number of qubits in the GHZ state.

    Returns:
        Circuit that creates a GHZ state.
    """
    circuit = Circuit().h(0)
    for i in range(num_qubits - 1):
        circuit.cnot(i, i + 1)
    return circuit
