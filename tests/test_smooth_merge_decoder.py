"""End-to-end tests for SmoothMergeMWPMDecoder against real Aer counts.

Run under pytest:      .venv/bin/pytest tests/
Without pytest:        PYTHONPATH=. .venv/bin/python tests/test_smooth_merge_decoder.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import XGate

from sim_helpers import readout_start, run_all, run_counts

from lib.surface_code.merge_decoder import SmoothMergeMWPMDecoder
from lib.surface_code.surface_code import SmoothMergeCircuit

D = 3
T = 3
SHOTS = 200


def _decoder(basis="z", flip=None):
    code = SmoothMergeCircuit(d=D, T=T, basis=basis, flip=flip)
    return code, SmoothMergeMWPMDecoder(code)


def _qubit(qc, reg_name, index):
    for q in qc.qubits:
        reg = qc.find_bit(q).registers[0]
        if reg[0].name == reg_name and reg[1] == index:
            return q
    raise ValueError(f"{reg_name}[{index}] not found")


def _inject_before_readout(qc, targets):
    """targets: list of (gate, register name, qubit index)."""
    start = readout_start(qc)
    for gate, reg_name, index in targets:
        qc.data.insert(
            start, CircuitInstruction(gate, (_qubit(qc, reg_name, index),), ()))
    return qc


def _wrong(dec, counts, expected):
    return sum(f for k, f in counts.items() if dec.decode_string(k) != expected)


def test_schedule_is_read_from_the_circuit():
    code, dec = _decoder()
    kinds = [k for _, k, _ in dec._rounds]

    # T-1 intact rounds per code, then T-1 seam rounds and d merged rounds
    assert kinds.count("uz") == code.T + D
    assert kinds.count("lz") == code.T + D
    assert kinds.count("seam") == code.T + D
    # the seam only starts after both codes' intact rounds (2 registers each)
    assert dec._first_seam_time == 4 * code.T

    # checks: upper plaquettes, lower plaquettes, then the single joint seam
    assert len(dec.checks) == len(code.upper_code.zplaqs) \
        + len(code.lower_code.zplaqs) + 1
    assert all(reads[-1][0] == dec.M for reads in dec._reads)


def test_clean_runs_decode_to_the_prepared_logical():
    for basis in ("z", "x"):
        for log in ("0", "1"):
            code, dec = _decoder(basis)
            counts = run_counts(code.circuit[log], shots=SHOTS)
            # The circuit's own readout is the target. (In the x basis the
            # merged patch's full-column parity is 0 for *both* prepared
            # logicals: each code's Z_L flip cancels across the seam.)
            lms = {code.logical_measurement(k, basis=basis) for k in counts}
            assert len(lms) == 1 and -1 not in lms, f"{basis}/{log}: {lms}"
            assert _wrong(dec, counts, lms.pop()) == 0, f"{basis}/{log}"


def test_single_x_error_is_corrected_basis_z():
    """One X on any merged-patch data qubit before readout."""
    code, dec = _decoder()
    for index in range(D ** 2):
        for reg in ("code_qubit", "lower_code_qubit"):
            qc = _inject_before_readout(
                code.circuit["0"].copy(), [(XGate(), reg, index)])
            counts = run_counts(qc, shots=100)
            assert _wrong(dec, counts, 0) == 0, f"{reg}[{index}]"


def test_seam_parity_tracks_a_flipped_upper_logical():
    """flip='x' flips the upper code's Z logical, so the joint parity is 1."""
    code, dec = _decoder(flip=None)
    counts = run_counts(code.circuit["0"], shots=SHOTS)
    assert all(dec.decode_full(k)["seam_raw"] == 0 for k in counts)

    code, dec = _decoder(flip="x")
    counts = run_counts(code.circuit["0"], shots=SHOTS)
    assert all(dec.decode_full(k)["seam_raw"] == 1 for k in counts)


def test_d2_merges_decode_cleanly():
    """At d=2 the class already folds the seam into one weight-4 group."""
    code = SmoothMergeCircuit(d=2, T=3, basis="z")
    dec = SmoothMergeMWPMDecoder(code)
    counts = run_counts(code.circuit["0"], shots=100)
    assert all(dec.decode_string(k) == 0 for k in counts)
    assert all(dec.decode_seam(k) == 0 for k in counts)


def test_both_observables_are_reported():
    code, dec = _decoder()
    counts = run_counts(code.circuit["0"], shots=50)
    for key in counts:
        full = dec.decode_full(key)
        assert set(full) == {"raw", "predicted", "corrected", "logical",
                             "ambiguous", "seam_raw", "seam_corrected"}
        assert full["logical"] == full["corrected"][0]
        assert dec.decode_seam(key) == full["seam_corrected"]


if __name__ == "__main__":
    sys.exit(run_all(globals(), "smooth merge decoder"))
