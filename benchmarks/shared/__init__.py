"""Shared benchmark components for consistent testing across orchestration frameworks."""

from .vqe_h2 import (
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_SHOTS,
    H2_GROUND_STATE_ENERGY,
    H2_HAMILTONIAN,
    build_braket_circuit,
    compute_expectation_from_counts,
    compute_h2_energy,
    get_pauli_terms,
    run_vqe_optimization,
)

__all__ = [
    'DEFAULT_MAX_ITERATIONS',
    'DEFAULT_SHOTS',
    'H2_GROUND_STATE_ENERGY',
    'H2_HAMILTONIAN',
    'build_braket_circuit',
    'compute_expectation_from_counts',
    'compute_h2_energy',
    'get_pauli_terms',
    'run_vqe_optimization',
]
