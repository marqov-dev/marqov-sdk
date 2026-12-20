# Installing Marqov

```bash
pip install marqov
```

The base install gives you `Circuit`, the `@task` and `@workflow` decorators,
the workflow engine, the platform client (`MarqovClient`, `Job`,
`marqov watch`) and `LocalExecutor`. Everything that talks to another framework
or provider is an optional extra:

```bash
pip install "marqov[braket]"            # one extra
pip install "marqov[qiskit,cirq]"       # several
pip install "marqov[all]"               # the bundle described below
```

Marqov needs Python 3.12 or later. See the
[Python compatibility matrix](python-compatibility.md) for what is qualified on
Python 3.13.

## Every extra

"In `[all]`" means `pip install "marqov[all]"` installs everything that extra
does. `tests/test_installation_doc.py` checks this table against
`pyproject.toml`, so an extra cannot be added without a row here.

| Extra | What it adds | In `[all]` | Limits |
|---|---|---|---|
| `braket` | `BraketExecutor` (AWS Braket), `Circuit.to_braket()` and `from_braket()`, and `MarqovDevice` with `local` or `marqov-sim` | Yes | |
| `qiskit` | `Circuit.to_qiskit()` and `from_qiskit()` | Yes | Qiskit below 2.6 (see `pyproject.toml`) |
| `ibm` | `IBMExecutor` (IBM Quantum, through Qiskit Runtime) | Yes | Qiskit below 2.6 |
| `azure` | `AzureQuantumExecutor`, with the vendor's Qiskit and Cirq adapters | Yes | `azure-quantum` 3.12.x; see [Azure installation](azure-installation.md) |
| `ionq` | `IonQExecutor` (IonQ Direct) | Yes | |
| `rigetti` | `RigettiExecutor` (Rigetti QCS) | Yes | Python 3.12 only: pyQuil does not install on 3.13 |
| `pyquil` | `Circuit.to_pyquil()` and `from_pyquil()` | Yes | Python 3.12 only, as above |
| `cirq` | `Circuit.to_cirq()` and `from_cirq()` | Yes | |
| `pytket` | `Circuit.to_pytket()` | Yes | |
| `quantinuum` | `QuantinuumExecutor` (through pytket) | Yes | |
| `pennylane` | `Circuit.to_pennylane()` and `from_pennylane()`, and `LightningExecutor` with `lightning.qubit` | Yes | See the [Lightning guide](lightning.md) |
| `lightning-kokkos` | `LightningExecutor` with `lightning.kokkos` | No | Linux x86_64 and aarch64, macOS arm64 |
| `cudaq` | `CudaqExecutor` (CUDA-Q) | No | The CUDA-Q runtime installs on Linux only; elsewhere only the Qiskit conversion it uses is installed |
| `clifft` | `ClifftExecutor` (exact near-Clifford simulation), pinned to `clifft==0.14.0`; see the [Clifft guide](clifft.md) | No | Wheels for macOS arm64, Linux x86_64 and aarch64, Windows x86_64; elsewhere the extra installs nothing |
| `qutip` | QuTiP solvers and `marqov.qutip.record` | Yes | |
| `openqasm` | `Circuit.to_openqasm()` and `from_openqasm()`, and `client.submit(Circuit)` to the hosted platform | Yes | |
| `watch` | A live, coloured table for `marqov watch` | No | Without it, `marqov watch` prints plain text |

`dev` is for working on the SDK itself (tests, ruff, mypy); see
[CONTRIBUTING.md](../CONTRIBUTING.md).

## What goes in `[all]`

`[all]` holds the frameworks and providers that install from PyPI on every
platform Marqov supports. It leaves out:

- packages that install only on some platforms (`cudaq`, `lightning-kokkos`,
  `clifft`);
- `watch`, which only changes how `marqov watch` looks.

`tests/test_installation_doc.py` checks the first rule: no requirement in
`[all]` is limited to some platforms.

`[all]` does not install on Python 3.13, because it includes pyQuil. On 3.13,
install the extras you need instead.

## Providers you install separately

Four providers are supported but have no extra. Each needs its own install
steps, usually in its own environment.

| Provider | Why it is not an extra | How to install |
|---|---|---|
| Quantum Brilliance (`qristal`) | Not on PyPI: Qristal is built from source or used from its Docker image | [Qristal documentation](https://qristal.readthedocs.io/); see also [Qristal qualification](qualification/qristal.md) |
| Qilimanjaro (`qilisdk`), for `QiliSDKExecutor` and `SpeQtrumExecutor` | An extra was tried and reverted: `uv` resolves every extra together, so qilisdk's NumPy requirement clashing with Marqov's own NumPy limit broke the lockfile for everyone, including people who never asked for qilisdk | `pip install qilisdk==0.3.0`; see [QiliSDK](qilisdk.md) |
| Alice & Bob (`qiskit-alice-bob-provider`) | The qualified release needs Qiskit 1.x, while the `ibm` extra uses Qiskit 2.x | In a separate environment; see [Alice & Bob](alice-bob.md) |
| CESGA CUNQA | Not on PyPI, and it pins `qiskit==1.2.4` exactly, which would pull the whole lockfile down to that version | Build from source (`CESGA-Quantum-Spain/cunqa`) and install `qiskit==1.2.4` in that environment |

The rule for new providers is in CONTRIBUTING.md: if a provider's
dependencies do not fit inside Marqov's own version limits on every platform,
document a manual install instead of adding an extra.
