"""Helpers shared by the Aer-based decoder tests.

These import cleanly both under pytest and when a test file is run directly,
provided the importing module has already put the repository root on the path
(``conftest.py`` does it for pytest; each test file does it for direct runs).
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from qiskit.circuit import CircuitInstruction
from qiskit_aer import AerSimulator


def locate(bits):
    """(register name, offset) for a qubit or clbit location."""
    reg, off = bits.registers[0]
    return reg.name, off


def first_measure_index(qc, reg_name):
    """Index of the first measure instruction that writes into ``reg_name``."""
    for i, inst in enumerate(qc.data):
        if inst.operation.name != "measure":
            continue
        cname, _ = locate(qc.find_bit(inst.clbits[0]))
        if cname == reg_name:
            return i
    raise ValueError(f"no measure instruction writes into {reg_name!r}")


def inject_before(qc, gates, reg_name):
    """Slip ``(gate, data_qubit)`` gates in just before ``reg_name`` is written.

    Used to inject a known error at a known point in the schedule: pass
    ``"code_bit"`` for an error before readout, or a ``round_*_zplaq_bit``
    register to land the error inside a particular syndrome round.
    """
    idx = first_measure_index(qc, reg_name)
    for gate, q in gates:
        qc.data.insert(idx, CircuitInstruction(gate, (qc.qubits[q],), ()))
    return qc


def readout_start(qc):
    """Index of the first instruction of the final data readout block.

    Walks back over the basis-change ``H`` layer that ``readout()`` applies when
    the data is measured in the X basis. An error injected *after* that layer
    commutes with the measurement and has no effect, so injections meant to
    model a data error before readout must land before it.
    """
    start = first_measure_index(qc, "code_bit")
    while start > 0:
        prev = qc.data[start - 1]
        if (prev.operation.name == "h"
                and all(locate(qc.find_bit(q))[0].endswith("code_qubit")
                        for q in prev.qubits)):
            start -= 1
        else:
            break
    return start


def inject_before_readout(qc, gates):
    """Slip gates in ahead of the final data readout (before any basis H)."""
    idx = readout_start(qc)
    for gate, q in gates:
        qc.data.insert(idx, CircuitInstruction(gate, (qc.qubits[q],), ()))
    return qc


def run_counts(qc, shots=200, seed=1, noise_model=None):
    """Sample a circuit on Aer and return its ``get_counts()`` dictionary.

    Uses the stabilizer method: these are Clifford circuits, and the merged
    two-code circuits have far too many qubits for a statevector.
    """
    sim = AerSimulator(method="stabilizer", noise_model=noise_model)
    result = sim.run(qc, shots=shots, seed_simulator=seed).result()
    return result.get_counts()


def run_all(namespace, title):
    """Run every ``test_*`` callable in ``namespace``; return a process code.

    Lets each test module double as a plain script (no pytest required).
    """
    failures = []
    for name in sorted(namespace):
        fn = namespace[name]
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            print(f"  [PASS] {name}")
        except AssertionError as exc:
            print(f"  [FAIL] {name}: {exc}")
            failures.append(name)
        except Exception as exc:  # noqa: BLE001 - report and keep going
            print(f"  [ERROR] {name}: {type(exc).__name__}: {exc}")
            failures.append(name)
    print()
    if failures:
        print(f"{title}: {len(failures)} FAILED -> {failures}")
    else:
        print(f"{title}: ALL PASSED")
    return 1 if failures else 0
