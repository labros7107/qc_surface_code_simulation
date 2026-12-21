# -*- coding: utf-8 -*-
"""
Minimum-weight perfect matching (MWPM) decoder for :class:`SmoothMergeCircuit`.

``SmoothMergeCircuit`` stitches two d x d rotated surface codes into one 2d x d
patch along a Z-type seam. ``MWPM_Decoder`` cannot decode it: it indexes its
matching graph as one shared stabiliser axis spanning every round, and builds
the graph from a single code's ``z_stabilizer_ops`` / ``_logicals``. The merged
circuit measures **two** codes (upper and lower) plus seam ancillas, and which
checks are live changes from phase to phase.

Like :class:`SplitMergeMWPMDecoder` this decoder works from the **emitted
Qiskit circuit**:

  - the round schedule is read from the circuit, so it keeps working as the
    class evolves;
  - detectors are sparse ``(check, read time)`` pairs that actually exist;
  - the graph comes from physical fault mechanisms, so a check that is not live
    in a round simply produces no detectors there.

Checks are labelled on the *merged* patch. Data qubits are ``("u", i)`` for
upper-code qubit ``i`` and ``("l", j)`` for lower-code qubit ``j``.

Which checks are in the graph depends on the decoded basis:

  - basis "z": every upper Z plaquette, every lower Z plaquette, and **one
    joint seam check**. Only the XOR of the seam ancillas is a true stabiliser:
    for d >= 3 an individual seam Z-check anticommutes with the codes' X
    plaquettes, which is why the class folds d=2 into one weight-4 group. All
    of these detect X errors, so they belong in one graph.
  - basis "x": every upper X plaquette and every lower X plaquette. The seam
    checks are Z-type, so they detect X errors -- a different error type from
    the Z errors that flip X_L -- and are deliberately excluded.

Two observables are reported:

``logical``
    the merged patch's Z_L (basis "z") or X_L (basis "x"). Fault id 0 is the
    first boundary representative (upper code's top row / the patch's left
    column), fault id 1 the second (lower code's bottom row / right column).

``seam_parity``
    the joint parity Z_L(upper) * Z_L(lower) measured by the seam ancillas --
    the lattice-surgery observable. It is read off the last seam round and, in
    the z basis, corrected by the same inferred logical flips (an odd flip of
    either code's logical flips the joint parity). In the x basis the seam is
    not decoded, so ``seam_corrected`` equals ``seam_raw``.

Phases and boundaries
---------------------
Timeline: T-1 upper intact rounds, T-1 lower intact rounds, T-1 seam rounds,
then d merged rounds (upper + lower + seam), then readout.

In the z basis, before the seam is ever measured each code is a standalone
patch, so its inward-facing row is a real boundary -- an error chain may
terminate there without touching the logical. Those neutral boundary edges are
attached only while no seam check is live; from the first merged round the seam
check covers that row, so the chain is absorbed internally instead.
"""

import numpy as np
import pymatching


def _supports(plaqs):
    """Strip the ``None`` padding from each plaquette."""
    return [frozenset(q for q in plaq if q is not None) for plaq in plaqs]


class SmoothMergeMWPMDecoder:
    """MWPM decoder for ``SmoothMergeCircuit`` results from Aer.

    Args:
        code (SmoothMergeCircuit): The circuit to decode. Its ``basis`` selects
            the decoded check type ('z' plaquettes and the Z seam against the
            top and bottom rows, or 'x' plaquettes against the left and right
            columns).
        weights (dict): Optional edge weights keyed by mechanism type, e.g.
            ``{'data': 1.0, 'measurement': 1.0}``. Defaults to weight 1 for
            every mechanism.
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
        self.d = code.d
        n = self.d ** 2
        w = self.d
        # the Z-type seam checks only belong in a z-basis graph
        self._has_seam = self.basis == "z"

        if self.basis == "z":
            upper = _supports(code.upper_code.zplaqs)
            lower = _supports(code.lower_code.zplaqs)
            self._B = [frozenset(("u", q) for q in range(w)),
                       frozenset(("l", q) for q in range(n - w, n))]
            # while the codes are separate, each one's inward-facing row is a
            # real boundary (terminating there flips no logical)
            self._inner = [frozenset(("u", q) for q in range(n - w, n)),
                           frozenset(("l", q) for q in range(w))]
        else:
            upper = _supports(code.upper_code.xplaqs)
            lower = _supports(code.lower_code.xplaqs)
            left = frozenset([("u", q) for q in range(n) if q % w == 0]
                             + [("l", q) for q in range(n) if q % w == 0])
            right = frozenset([("u", q) for q in range(n) if q % w == w - 1]
                              + [("l", q) for q in range(n) if q % w == w - 1])
            self._B = [left, right]
            self._inner = [frozenset(), frozenset()]

        self.num_upper = len(upper)
        self.num_lower = len(lower)
        self.checks = (
            [("upper", frozenset(("u", i) for i in sup)) for sup in upper]
            + [("lower", frozenset(("l", j) for j in sup)) for sup in lower])
        if self._has_seam:
            self.checks.append(("seam", frozenset(
                x for group in code.merge_groups for ui, li in group
                for x in (("u", ui), ("l", li)))))

        if weights is None:
            weights = {}
        self._w_data = weights.get("data", 1.0)
        self._w_meas = weights.get("measurement", 1.0)

        self._parse_schedule()
        self._build_detectors()
        self.matching = self._build_matching()

    # ------------------------------------------------------------------
    # schedule
    # ------------------------------------------------------------------
    @staticmethod
    def _locate(bits):
        reg, off = bits.registers[0]
        return reg.name, off

    def _parse_schedule(self):
        """Recover the round schedule from the emitted circuit.

        Sets ``self._rounds`` (one entry per syndrome register, in creation
        order), the two readout maps, ``self._reads`` (per check, its ordered
        read times), ``self._first_seam_time`` and ``self._last_seam_reg``.
        """
        qc = self.code.circuit["0"]
        cregs = list(qc.cregs)
        self._group = {r.name: i for i, r in enumerate(reversed(cregs))}

        per_reg = {}
        for inst in qc.data:
            if inst.operation.name != "measure":
                continue
            qname, qoff = self._locate(qc.find_bit(inst.qubits[0]))
            cname, coff = self._locate(qc.find_bit(inst.clbits[0]))
            per_reg.setdefault(cname, {})[coff] = (qname, qoff)

        self._rounds = []          # (register, kind, {check index: bit offset})
        self._readout = {}         # "u"/"l" -> {data index: bit offset}
        self._last_seam_reg = None
        for r in cregs:
            entries = per_reg.get(r.name, {})
            bits = {qoff: coff for coff, (_, qoff) in entries.items()}
            if r.name == "code_bit":
                self._readout["u"] = bits
            elif r.name == "lower_code_bit":
                self._readout["l"] = bits
            elif r.name.endswith("_zplaq_bit"):
                self._rounds.append(
                    (r.name, "lz" if r.name.startswith("lower_") else "uz",
                     bits))
            elif r.name.endswith("_xplaq_bit"):
                self._rounds.append(
                    (r.name, "lx" if r.name.startswith("lower_") else "ux",
                     bits))
            elif r.name.endswith("_merge_bit"):
                self._rounds.append((r.name, "seam", bits))
                self._last_seam_reg = r.name

        if set(self._readout) != {"u", "l"}:
            raise ValueError("Expected both code_bit and lower_code_bit "
                             "readouts; build the circuit with is_final=True.")

        self.M = len(self._rounds)
        seam_times = [t for t, (_, kind, _) in enumerate(self._rounds)
                      if kind == "seam"]
        self._first_seam_time = seam_times[0] if seam_times else self.M

        wanted = {"upper": "uz" if self.basis == "z" else "ux",
                  "lower": "lz" if self.basis == "z" else "lx",
                  "seam": "seam"}
        offsets = {"upper": 0, "lower": self.num_upper,
                   "seam": self.num_upper + self.num_lower}
        self._reads = []
        for ci, (kind, _sup) in enumerate(self.checks):
            reads = []
            if kind == "seam":
                # the joint check is the XOR of every bit in the seam register
                for t, (reg, rkind, entries) in enumerate(self._rounds):
                    if rkind == "seam":
                        reads.append((t, reg, tuple(sorted(entries))))
            else:
                local = ci - offsets[kind]
                for t, (reg, rkind, entries) in enumerate(self._rounds):
                    if rkind == wanted[kind] and local in entries:
                        reads.append((t, reg, (entries[local],)))
            reads.append((self.M, None, ()))     # readout-inferred
            self._reads.append(reads)

    def _seam_live(self, t):
        """True once the seam checks are being measured (post-merge)."""
        return t >= self._first_seam_time

    def _build_detectors(self):
        self.detector_index = {}
        nid = 0
        for ci, reads in enumerate(self._reads):
            for t, _, _ in reads:
                self.detector_index[(ci, t)] = nid
                nid += 1
        self.num_detectors = nid

    # ------------------------------------------------------------------
    # graph
    # ------------------------------------------------------------------
    def _next_read(self, ci, tau):
        for t, _, _ in self._reads[ci]:
            if t >= tau:
                return t
        return self._reads[ci][-1][0]

    def _boundary_ids(self, ci, t):
        """Fault-id sets for the boundary edges of check ``ci`` at time ``t``.

        An empty set is a neutral boundary: terminating there flips no logical.
        """
        kind, sup = self.checks[ci]
        if kind == "seam":
            return []
        ids = []
        if sup & self._B[0]:
            ids.append({0})
        if sup & self._B[1]:
            ids.append({1})
        if self._has_seam and not self._seam_live(t) and sup & self._inner[0]:
            ids.append(set())
        return ids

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

        # measurement errors: consecutive reads of the same check
        for ci, reads in enumerate(self._reads):
            for i in range(len(reads) - 1):
                add(idx[(ci, reads[i][0])], idx[(ci, reads[i + 1][0])],
                    self._w_meas)

        # data errors: a fault on a merged-patch qubit flips every check
        # containing it, starting at each check's first read at or after it
        qubits = [("u", i) for i in range(self.d ** 2)] + \
                 [("l", j) for j in range(self.d ** 2)]
        for v in qubits:
            containing = [ci for ci, (_, sup) in enumerate(self.checks)
                          if v in sup]
            if len(containing) < 2:
                continue
            for tau in range(self.M + 1):
                verts = [idx[(ci, self._next_read(ci, tau))]
                         for ci in containing]
                for a in range(len(verts)):
                    for b in range(a + 1, len(verts)):
                        add(verts[a], verts[b], self._w_data)

        # boundaries
        for ci, reads in enumerate(self._reads):
            for t, _, _ in reads:
                for fault_ids in self._boundary_ids(ci, t):
                    matching.add_boundary_edge(
                        idx[(ci, t)], weight=self._w_data,
                        fault_ids=fault_ids, merge_strategy="independent")
        return matching

    # ------------------------------------------------------------------
    # decoding
    # ------------------------------------------------------------------
    def _grids(self, tokens):
        """(upper grid, lower grid); Qiskit prints the lower token first."""
        return (self.code._token2rows(tokens[1]),
                self.code._token2rows(tokens[0]))

    def _readout_parity(self, ci, grids):
        total = 0
        for side, i in self.checks[ci][1]:
            grid = grids[0] if side == "u" else grids[1]
            total += grid[i // self.d][i % self.d]
        return total % 2

    def _seam_parity(self, tokens):
        """Raw joint parity from the last seam round's ancilla outcomes."""
        token = tokens[self._group[self._last_seam_reg]]
        return sum(int(b) for b in token) % 2

    def _raw_logicals(self, grids):
        """The two boundary representatives of the merged patch's logical."""
        d = self.d
        if self.basis == "z":
            return (sum(grids[0][0]) % 2, sum(grids[1][-1]) % 2)
        left = sum(grid[y][0] for grid in grids for y in range(d)) % 2
        right = sum(grid[y][-1] for grid in grids for y in range(d)) % 2
        return (left, right)

    def syndrome_from_string(self, string):
        """Convert one Aer result string into a pymatching syndrome vector."""
        tokens = string.split(" ")
        grids = self._grids(tokens)

        syndrome = np.zeros(self.num_detectors, dtype=np.uint8)
        for ci, reads in enumerate(self._reads):
            previous = 0
            for t, reg, offsets in reads:
                if reg is None:
                    value = self._readout_parity(ci, grids)
                else:
                    token = tokens[self._group[reg]]
                    last = len(token) - 1
                    value = 0
                    for off in offsets:
                        value ^= int(token[last - off])
                if value != previous:
                    syndrome[self.detector_index[(ci, t)]] = 1
                previous = value
        return syndrome

    def predict(self, string):
        """Return ``(p0, p1)``, the predicted logical-boundary flips."""
        predicted = self.matching.decode(self.syndrome_from_string(string))
        return int(predicted[0]), int(predicted[1])

    def decode_full(self, string, logical="0"):
        """Decode a shot: the merged-patch logical and the seam parity.

        Returns:
            dict: ``raw``, ``predicted`` and ``corrected`` boundary pairs, the
            merged-patch ``logical`` bit (the first boundary's corrected value),
            ``ambiguous`` (the two corrected boundaries disagree), plus
            ``seam_raw`` and ``seam_corrected`` -- the joint parity measured at
            the last seam round and its corrected value.
        """
        tokens = string.split(" ")
        raw = self._raw_logicals(self._grids(tokens))
        predicted = self.predict(string)
        corrected = (raw[0] ^ predicted[0], raw[1] ^ predicted[1])
        seam_raw = self._seam_parity(tokens)
        seam_corrected = (seam_raw ^ predicted[0] ^ predicted[1]
                          if self._has_seam else seam_raw)
        return {
            "raw": raw,
            "predicted": predicted,
            "corrected": corrected,
            "logical": corrected[0],
            "ambiguous": corrected[0] != corrected[1],
            "seam_raw": seam_raw,
            "seam_corrected": seam_corrected,
        }

    def decode_string(self, string, logical="0"):
        """Return the corrected merged-patch logical bit for a shot."""
        if logical not in ("0", "1"):
            raise ValueError("logical must be '0' or '1'")
        return self.decode_full(string)["logical"]

    def decode_seam(self, string):
        """Return the corrected joint (seam) parity for a shot."""
        return self.decode_full(string)["seam_corrected"]

    def decode_counts(self, counts, logical="0"):
        """Decode an Aer ``get_counts()`` dictionary.

        Returns:
            dict: Mapping of result string -> corrected logical bit.
        """
        return {key: self.decode_string(key, logical) for key in counts}
