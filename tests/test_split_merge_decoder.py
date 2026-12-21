"""End-to-end tests for ``SplitMergeMWPMDecoder`` against real Aer counts.

Run under pytest:      .venv/bin/pytest tests/
Without pytest:        PYTHONPATH=. .venv/bin/python tests/test_split_merge_decoder.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from qiskit.circuit.library import XGate, ZGate

from sim_helpers import (inject_before, inject_before_readout, run_all,
                         run_counts)

from lib.surface_code.surface_code import SplitMerge4x2Circuit
from lib.surface_code.split_merge_decoder import SplitMergeMWPMDecoder

T = 3
SHOTS = 200


def _decoder(basis="z"):
    code = SplitMerge4x2Circuit(T=T, basis=basis)
    return code, SplitMergeMWPMDecoder(code)


def _wrong_shots(decoder, counts, expected):
    """Total shot frequency that decodes to the wrong logical."""
    return sum(freq for key, freq in counts.items()
               if decoder.decode_string(key) != expected)


def test_schedule_is_read_from_the_circuit():
    """The schedule must come from the emitted circuit, not a fixed sequence."""
    code, dec = _decoder()

    z_rounds = [round_ for round_ in dec._rounds if round_[1] == "z"]
    z_times = [t for t, round_ in enumerate(dec._rounds) if round_[1] == "z"]
    assert len(z_rounds) == code.T
    # 5 Z checks in the intact rounds, 4 once the seam check is dropped
    assert [len(round_[2]) for round_ in z_rounds] == [5, 5, 5, 4, 4, 4]

    # exactly one check touches neither logical boundary: the seam
    seam = [p for p, sup in enumerate(dec.checks)
            if not (set(sup) & set(dec.boundaries[0])
                    or set(sup) & set(dec.boundaries[1]))]
    assert seam == [4]

    # the seam is measured only in the intact rounds, then closed by the
    # readout-inferred gap detector at time M
    reads = [t for t, _, _ in dec._reads[seam[0]]]
    assert [t for t in reads if t != dec.M] == z_times[:T]
    assert reads[-1] == dec.M


def test_clean_runs_decode_to_the_prepared_logical():
    for basis in ("z", "x"):
        for log in ("0", "1"):
            code, dec = _decoder(basis)
            counts = run_counts(code.circuit[log], shots=SHOTS)
            assert _wrong_shots(dec, counts, int(log)) == 0, f"{basis}/{log}"
            assert not any(dec.decode_full(k)["ambiguous"] for k in counts)


def test_single_x_error_before_readout_is_corrected():
    """One X on any data qubit, after the last syndrome round."""
    code, dec = _decoder()
    for q in range(code.n):
        qc = inject_before_readout(code.circuit["0"].copy(), [(XGate(), q)])
        counts = run_counts(qc, shots=100)
        assert _wrong_shots(dec, counts, 0) == 0, f"qubit {q}"


def test_single_x_error_at_the_split_is_corrected():
    """One X on any data qubit as the patch splits (the novel case).

    This is the strongest test of the changing-live-set construction: the seam
    check is gone from here on, so seam-adjacent errors can only be resolved
    through the readout-inferred gap detector.
    """
    code, dec = _decoder()
    target = f"round_{T}_zplaq_bit"   # first split round
    for q in range(code.n):
        qc = inject_before(code.circuit["0"].copy(), [(XGate(), q)], target)
        counts = run_counts(qc, shots=100)
        assert _wrong_shots(dec, counts, 0) == 0, f"qubit {q}"


def test_d2_ambiguities_do_not_crash():
    """Cases that are genuinely ambiguous at d=2 must still return a result."""
    # weight-2 X_L (q0 + q6): a true logical error, so either minimum-weight
    # explanation is defensible -- assert only a well-formed result.
    code, dec = _decoder()
    qc = inject_before_readout(code.circuit["0"].copy(),
                               [(XGate(), 0), (XGate(), 6)])
    keys = run_counts(qc, shots=100)
    assert all(set(dec.decode_full(k)) ==
               {"raw", "predicted", "corrected", "logical", "ambiguous"}
               for k in keys)

    # single Z errors in the x basis are detection-only: every X check touches
    # both the left and right boundary, so a lone syndrome is ambiguous.
    code, dec = _decoder("x")
    qc = inject_before_readout(code.circuit["0"].copy(), [(ZGate(), 0)])
    assert all(dec.decode_string(k) in (0, 1)
               for k in run_counts(qc, shots=100))


if __name__ == "__main__":
    sys.exit(run_all(globals(), "split/merge decoder"))
