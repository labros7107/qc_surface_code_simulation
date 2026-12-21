"""End-to-end tests for ``MWPM_Decoder`` (``SurfaceCodeCircuit``) on Aer counts.

Run under pytest:      .venv/bin/pytest tests/
Without pytest:        PYTHONPATH=. .venv/bin/python tests/test_mwpm_decoder.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from qiskit.circuit.library import XGate

from sim_helpers import inject_before, run_all, run_counts

from lib.surface_code.decoder import MWPM_Decoder
from lib.surface_code.surface_code import SurfaceCodeCircuit


def test_clean_run_decodes_to_the_prepared_logical():
    code = SurfaceCodeCircuit(d=3, T=3, basis="z")
    dec = MWPM_Decoder(code)
    counts = run_counts(code.circuit["0"], shots=100)
    assert all(dec.decode_string(k) == [0, 0] for k in counts)


def test_single_x_error_is_corrected():
    code = SurfaceCodeCircuit(d=3, T=3, basis="z")
    dec = MWPM_Decoder(code)
    qc = inject_before(code.circuit["0"].copy(), [(XGate(), 0)], "code_bit")
    counts = run_counts(qc, shots=100)
    # the injected error flipped a logical readout before correction...
    assert any(code.string2raw_logicals(k) != ["0", "0"] for k in counts)
    # ...and MWPM restores the prepared logical
    assert all(dec.decode_string(k) == [0, 0] for k in counts)


def test_d2_builds_and_decodes():
    """Regression: d=2 used to raise 'Parallel edges not permitted'."""
    for basis in ("z", "x"):
        code = SurfaceCodeCircuit(d=2, T=3, basis=basis)
        dec = MWPM_Decoder(code)
        counts = run_counts(code.circuit["0"], shots=50)
        assert all(dec.decode_string(k) == [0, 0] for k in counts), basis


if __name__ == "__main__":
    sys.exit(run_all(globals(), "MWPM decoder"))
