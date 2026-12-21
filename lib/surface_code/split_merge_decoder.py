# -*- coding: utf-8 -*-
"""
Minimum-weight perfect matching (MWPM) decoder for the standalone split/merge
patch (:class:`~lib.surface_code.surface_code.SplitMerge4x2Circuit`).

``MWPM_Decoder`` (in ``decoder.py``) cannot be used here. It indexes vertices as
``p * layers + t`` — one shared stabiliser axis spanning every round — which
assumes a *fixed* check set with a *fixed* width in every round. The split/merge
patch drops the seam check while the patch is split, so its live check set
changes from round to round.

This decoder instead works from the **emitted Qiskit circuit**:

  - the round schedule is read off the circuit, so it keeps working when the
    currently-disabled ``split()`` / ``merge()`` / ``bottom_patch_gate()``
    phases are re-enabled;
  - detectors are ``(check, read time)`` pairs that *actually exist*, indexed
    sparsely, rather than a dense ``check x round`` grid;
  - the graph is built from physical fault mechanisms, so a check that stops
    being measured simply stops producing detectors.

The decoded observable is the **whole-patch logical**: the parity of the top
row (basis ``"z"``) or left column (basis ``"x"``) of the final data readout,
corrected by the MWPM prediction.

Detector model
--------------
For every check of the decoded type, its *reads* are the rounds in which it was
measured, plus the final readout-inferred parity ``M`` (available for every
check because ``readout()`` measures all data qubits). A detector exists at each
read and is the XOR of that read with the previous one (the first read is taken
against a virtual 0, since the ancillas are reset). For a check measured in
every round this gives the usual ``T + 1`` detectors; for the seam check, whose
measurements stop at the split, it gives the intact-round detectors plus one
**gap detector** at ``M`` that spans the split.

That gap detector is what makes seam-adjacent errors decodable: an X error on a
seam qubit during the split fires a live core check *and* the seam's gap
detector, which one space edge explains (no fault id — a seam qubit is not in
the logical row). Seam-boundary edges are deliberately *not* attached to the
core checks: that would give a genuine top-row error two equal-weight
explanations and break single-error correction.
"""

import numpy as np
import pymatching


class SplitMergeMWPMDecoder:
    """MWPM decoder for ``SplitMerge4x2Circuit`` results from Aer.

    Args:
        code (SplitMerge4x2Circuit): The circuit to decode. Its ``basis``
            selects the decoded check type (``"z"`` plaquettes against the top
            and bottom rows, or ``"x"`` plaquettes against the left and right
            columns).
        weights (dict): Optional edge weights keyed by mechanism type, e.g.
            ``{'data': 1.0, 'measurement': 1.0}``. Defaults to weight 1 for
            every mechanism, i.e. minimise the number of errors.
    """

    def __init__(self, code, weights=None):
        self.code = code
        if code.T == 0:
            raise ValueError("MWPM decoding requires at least one syndrome "
                             "measurement round (T > 0).")
        if not getattr(code, "_resets", True):
            raise ValueError("This decoder models post-reset syndrome rounds "
                             "only (resets=True).")

        self.basis = code.basis
        if self.basis == "z":
            self.checks = [[q for q in plaq if q is not None]
                           for plaq in code.zplaqs]
            self.boundaries = [self._row(0), self._row(code.height - 1)]
        else:
            self.checks = [[q for q in plaq if q is not None]
                           for plaq in code.xplaqs]
            self.boundaries = [self._col(0), self._col(code.width - 1)]

        if weights is None:
            weights = {}
        self._w_data = weights.get("data", 1.0)
        self._w_meas = weights.get("measurement", 1.0)

        self._parse_schedule()
        self._build_detectors()
        self.matching = self._build_matching()

    # ------------------------------------------------------------------
    # layout helpers
    # ------------------------------------------------------------------
    def _row(self, y):
        """Data qubits of row ``y`` (indices are row-major: ``x + width*y``)."""
        return list(range(y * self.code.width, (y + 1) * self.code.width))

    def _col(self, x):
        """Data qubits of column ``x``."""
        w = self.code.width
        return [x + w * y for y in range(self.code.height)]

    @staticmethod
    def _locate(bits):
        """(register name, offset) for a qubit or clbit location."""
        reg, off = bits.registers[0]
        return reg.name, off

    # ------------------------------------------------------------------
    # schedule: what was measured, when
    # ------------------------------------------------------------------
    def _parse_schedule(self):
        """Recover the round schedule from the emitted circuit.

        Sets ``self._rounds`` (one entry per syndrome register, in creation
        order, i.e. temporal order), ``self._readout`` (data index -> readout
        bit offset) and ``self._reads`` (per check: ordered read times).
        """
        qc = self.code.circuit["0"]
        cregs = list(qc.cregs)
        # Qiskit prints registers in reverse creation order
        self._group = {r.name: i for i, r in enumerate(reversed(cregs))}

        # classical register -> {bit offset: (quantum register name, index)}
        per_reg = {}
        for inst in qc.data:
            if inst.operation.name != "measure":
                continue
            qname, qoff = self._locate(qc.find_bit(inst.qubits[0]))
            cname, coff = self._locate(qc.find_bit(inst.clbits[0]))
            per_reg.setdefault(cname, {})[coff] = (qname, qoff)

        self._rounds = []       # (reg name, check type, {check: bit offset})
        self._readout = None    # data index -> readout bit offset
        for r in cregs:
            entries = per_reg.get(r.name, {})
            if r.name.endswith("_split_bit"):
                # a deterministic read of a reset ancilla, not a syndrome
                continue
            if r.name == "code_bit":
                self._readout = {qoff: coff
                                 for coff, (_, qoff) in entries.items()}
            elif r.name.endswith("_zplaq_bit"):
                self._rounds.append(
                    (r.name, "z", {qoff: coff
                                   for coff, (_, qoff) in entries.items()}))
            elif r.name.endswith("_xplaq_bit"):
                self._rounds.append(
                    (r.name, "x", {qoff: coff
                                   for coff, (_, qoff) in entries.items()}))
            elif r.name.endswith("_merge_bit"):
                # single-check re-measure (the re-enabled merge()); its type is
                # the type of the ancilla it reads
                ctype = None
                check_bits = {}
                for coff, (qname, qoff) in entries.items():
                    ctype = "z" if qname.startswith("zplaq") else "x"
                    check_bits[qoff] = coff
                self._rounds.append((r.name, ctype, check_bits))

        if self._readout is None:
            raise ValueError("No code_bit readout found; build the circuit "
                             "with is_final=True.")

        self.M = len(self._rounds)

        # ordered reads per decoded-type check, ending with the readout
        self._reads = []
        for p in range(len(self.checks)):
            reads = []
            for t, (reg, ctype, entries) in enumerate(self._rounds):
                if ctype == self.basis and p in entries:
                    reads.append((t, reg, entries[p]))
            reads.append((self.M, None, None))   # readout-inferred
            self._reads.append(reads)

    def _build_detectors(self):
        """Assign a flat pymatching vertex id to every existing (check, read)."""
        self.detector_index = {}
        nid = 0
        for p, reads in enumerate(self._reads):
            for t, _, _ in reads:
                self.detector_index[(p, t)] = nid
                nid += 1
        self.num_detectors = nid

    # ------------------------------------------------------------------
    # graph
    # ------------------------------------------------------------------
    def _next_read(self, p, tau):
        """First read of check ``p`` at or after time ``tau``."""
        for t, _, _ in self._reads[p]:
            if t >= tau:
                return t
        return self._reads[p][-1][0]

    def _build_matching(self):
        matching = pymatching.Matching()
        matching.ensure_num_fault_ids(2)
        idx = self.detector_index
        seen = set()

        def add(u, v, weight):
            key = (u, v) if u <= v else (v, u)
            if key in seen:
                return
            seen.add(key)
            matching.add_edge(u, v, weight=weight)

        # measurement errors: one per consecutive pair of reads of a check
        for p, reads in enumerate(self._reads):
            for i in range(len(reads) - 1):
                add(idx[(p, reads[i][0])], idx[(p, reads[i + 1][0])],
                    self._w_meas)

        # data errors: a fault on qubit v at time tau flips every check
        # containing v, starting at that check's first read at or after tau
        for v in range(self.code.n):
            containing = [p for p, sup in enumerate(self.checks) if v in sup]
            if len(containing) < 2:
                continue
            for tau in range(self.M + 1):
                verts = [idx[(p, self._next_read(p, tau))]
                         for p in containing]
                for a in range(len(verts)):
                    for b in range(a + 1, len(verts)):
                        add(verts[a], verts[b], self._w_data)

        # logical boundaries: fault id i <-> boundary i
        for p, sup in enumerate(self.checks):
            for bi, boundary in enumerate(self.boundaries):
                if set(sup) & set(boundary):
                    for t, _, _ in self._reads[p]:
                        matching.add_boundary_edge(
                            idx[(p, t)], weight=self._w_data,
                            fault_ids={bi}, merge_strategy="independent")
        return matching

    # ------------------------------------------------------------------
    # decoding
    # ------------------------------------------------------------------
    def _readout_grid(self, tokens):
        return self.code._token2rows(tokens[0])

    def _readout_parity(self, p, grid):
        """Readout-inferred syndrome bit for check ``p``."""
        flat = [grid[y][x]
                for y in range(self.code.height)
                for x in range(self.code.width)]
        return sum(flat[q] for q in self.checks[p]) % 2

    def syndrome_from_string(self, string):
        """Convert one Aer result string into a pymatching syndrome vector.

        Args:
            string (str): A result string from the Aer simulator.
        Returns:
            numpy.ndarray: Syndrome bit vector of length ``num_detectors``.
        """
        tokens = string.split(" ")
        grid = self._readout_grid(tokens)

        syndrome = np.zeros(self.num_detectors, dtype=np.uint8)
        for p, reads in enumerate(self._reads):
            previous = 0
            for t, reg, off in reads:
                if reg is None:
                    value = self._readout_parity(p, grid)
                else:
                    token = tokens[self._group[reg]]
                    value = int(token[len(token) - 1 - off])
                if value != previous:
                    syndrome[self.detector_index[(p, t)]] = 1
                previous = value
        return syndrome

    def predict(self, string):
        """Return ``(p0, p1)``, the predicted logical-boundary flips."""
        predicted = self.matching.decode(self.syndrome_from_string(string))
        return int(predicted[0]), int(predicted[1])

    def _raw_logicals(self, grid):
        """(first boundary parity, second boundary parity) of the readout."""
        if self.basis == "z":
            return int(sum(grid[0]) % 2), int(sum(grid[-1]) % 2)
        return (int(sum(grid[y][0] for y in range(len(grid))) % 2),
                int(sum(grid[y][-1] for y in range(len(grid))) % 2))

    def decode_full(self, string):
        """Decode a shot and return the raw, predicted and corrected values.

        Args:
            string (str): A result string from the Aer simulator.
        Returns:
            dict: ``raw``, ``predicted`` and ``corrected`` pairs, the
            whole-patch ``logical`` bit (the first boundary's corrected value)
            and ``ambiguous`` (True when the two corrected boundaries disagree,
            i.e. the shot was not correctable).
        """
        grid = self._readout_grid(string.split(" "))
        raw = self._raw_logicals(grid)
        predicted = self.predict(string)
        corrected = (raw[0] ^ predicted[0], raw[1] ^ predicted[1])
        return {
            "raw": raw,
            "predicted": predicted,
            "corrected": corrected,
            "logical": corrected[0],
            "ambiguous": corrected[0] != corrected[1],
        }

    def decode_string(self, string, logical="0"):
        """Return the MWPM-corrected whole-patch logical value for a shot.

        Args:
            string (str): A result string from the Aer simulator.
            logical (str): Accepted for signature symmetry with
                :meth:`MWPM_Decoder.decode_string`. This decoder has no use for
                the prepared logical (it never emits logical boundary nodes), so
                only the value is validated.
        Returns:
            int: The corrected logical bit.
        """
        if logical not in ("0", "1"):
            raise ValueError("logical must be '0' or '1'")
        return self.decode_full(string)["logical"]

    def decode_counts(self, counts, logical="0"):
        """Decode an Aer ``get_counts()`` dictionary.

        Args:
            counts (dict): Mapping of result string -> shot frequency.
            logical (str): Passed through to :meth:`decode_string`.
        Returns:
            dict: Mapping of result string -> corrected logical bit.
        """
        return {key: self.decode_string(key, logical) for key in counts}
