"""Qubit label validation checks every gate label before deduplication."""

from __future__ import annotations

import asyncio

import pytest

from marqov import Circuit, LocalExecutor


@pytest.mark.parametrize(
    "build",
    [
        lambda: Circuit().x(0).x(False),
        lambda: Circuit().x(1).x(True),
        lambda: Circuit().x(1).x(1.0),
        lambda: Circuit().x(0).cnot(False, 1),
    ],
)
def test_hidden_invalid_label_is_rejected_by_num_qubits_and_execution(build):
    circuit = build()
    with pytest.raises(ValueError, match="nonnegative integers"):
        _ = circuit.num_qubits
    with pytest.raises(ValueError, match="nonnegative integers"):
        asyncio.run(LocalExecutor().execute(circuit, shots=2))


def test_none_label_is_rejected_with_value_error_everywhere():
    circuit = Circuit().x(None)
    with pytest.raises(ValueError, match="nonnegative integers"):
        _ = circuit.num_qubits
    with pytest.raises(ValueError, match="nonnegative integers"):
        circuit.simulate()
    with pytest.raises(ValueError, match="nonnegative integers"):
        asyncio.run(LocalExecutor().execute(circuit, shots=2))
