"""
Erasure-aware MWPM decoding for circuits with heralded erasure (HERALDED_ERASE).

A HERALDED_ERASE replaces a qubit by a fully mixed one and writes a herald bit to the
measurement record, so in every shot we know which qubits were erased. A plain
decoder ignores that and treats each erasure as an unknown error. This decoder uses
it: in each shot, every matching edge an erased qubit could have caused has error
probability 1/2, so its weight log((1-p)/p) is set to 0. Matching then routes
corrections through the erased qubits for free.

How the edges are found: a copy of the circuit gets one DETECTOR per herald bit
(always 0 without noise, so it is a valid detector). In that copy's error model each
erasure error carries its herald detector, which names the edges it produces in the
normal model. X and Z parts of an erasure are single edges; a Y part is their union,
so it needs no edges of its own.

Usage
-----
    dec = HeraldDecoder(circuit)                     # enable_correlations=True by default
    failures = dec.sample_and_decode(shots=10_000, seed=1)   # (shots, observables)
    failures = dec.sample_and_decode(shots=10_000, seed=1, workers=6)   # same result, faster,
                                                                        # but see the crash note
    print(failures.mean(axis=0))                               # logical error rates
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pymatching
import stim

_HERALDED = {"HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}


def annotate_heralds(circuit: stim.Circuit) -> tuple[stim.Circuit, np.ndarray]:
    """Copy of the circuit with a DETECTOR on every herald bit.

    Returns the copy and a boolean mask over its detectors, True for herald detectors.
    """
    out, mask = stim.Circuit(), []
    for inst in circuit.flattened():
        out.append(inst)
        if inst.name == "DETECTOR":
            mask.append(False)
        elif inst.name in _HERALDED:
            n = len(inst.targets_copy())
            for k in range(n):
                out.append("DETECTOR", [stim.target_rec(k - n)])
                mask.append(True)
    return out, np.array(mask, dtype=bool)


class HeraldDecoder:
    """MWPM that zeroes the weights of erased qubits' edges, shot by shot."""

    def __init__(self, circuit: stim.Circuit, enable_correlations: bool = True):
        """enable_correlations: correlated matching (Y errors link X and Z edges), as in
        lib/mwpm.py. The herald reweighting is applied to the same graph either way."""
        self.circuit = circuit
        self.enable_correlations = enable_correlations
        dem = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        self.matching = pymatching.Matching.from_detector_error_model(
            dem, enable_correlations=enable_correlations)

        self.annotated, self.is_herald = annotate_heralds(circuit)
        # annotated detector index -> index in the normal model (heralds have none)
        to_base = np.cumsum(~self.is_herald) - 1
        herald_ids = np.cumsum(self.is_herald) - 1           # annotated index -> herald number
        self.edges: list[set[tuple[int, int | None]]] = [set() for _ in range(int(self.is_herald.sum()))]
        for inst in self.annotated.detector_error_model(approximate_disjoint_errors=True).flattened():
            if inst.type != "error":
                continue
            dets = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
            heralds = [d for d in dets if self.is_herald[d]]
            syndrome = sorted(int(to_base[d]) for d in dets if not self.is_herald[d])
            if len(heralds) != 1 or not 1 <= len(syndrome) <= 2:
                continue                                       # not an erasure, or a Y part
            u, v = (syndrome + [None])[:2]
            self.edges[int(herald_ids[heralds[0]])].add((u, v))

    def _set(self, edge, weight=None, saved=None):
        """Set an edge to weight 0 and return its old data, or restore saved data."""
        u, v = edge
        m = self.matching
        if v is None:
            if not m.has_boundary_edge(u):
                return None
            old = saved or m.get_boundary_edge_data(u)
            m.add_boundary_edge(u, fault_ids=old["fault_ids"],
                                weight=old["weight"] if weight is None else weight,
                                error_probability=old["error_probability"] if weight is None else 0.5,
                                merge_strategy="replace")
        else:
            if not m.has_edge(u, v):
                return None
            old = saved or m.get_edge_data(u, v)
            m.add_edge(u, v, fault_ids=old["fault_ids"],
                       weight=old["weight"] if weight is None else weight,
                       error_probability=old["error_probability"] if weight is None else 0.5,
                       merge_strategy="replace")
        return old

    def decode(self, syndrome: np.ndarray, heralds: np.ndarray) -> np.ndarray:
        """Predicted observable flips for one shot, given its syndrome and herald bits."""
        erased = set().union(*(self.edges[h] for h in np.flatnonzero(heralds))) if heralds.any() else set()
        saved = {e: self._set(e, weight=0.0) for e in erased}
        try:
            return self.matching.decode(syndrome, enable_correlations=self.enable_correlations)
        finally:
            for e, old in saved.items():
                if old is not None:
                    self._set(e, saved=old)

    def _decode_chunk(self, shots: int, seed: int | None) -> np.ndarray:
        """Sample and decode one chunk of shots with its own sampler seed."""
        dets, obs = self.annotated.compile_detector_sampler(seed=seed).sample(
            shots, separate_observables=True)
        syndromes, heralds = dets[:, ~self.is_herald], dets[:, self.is_herald]
        predictions = np.array([self.decode(s, h) for s, h in zip(syndromes, heralds)])
        return (predictions ^ obs).astype(np.uint8)

    def sample_and_decode(self, shots: int, seed: int | None = None, workers: int = 1,
                          chunk: int = 100) -> np.ndarray:
        """Sample the circuit and return the decoded failures, shape (shots, observables).

        workers: processes to decode in. Each builds its own decoder (a few seconds to
            build and up to about 1.4 GB on the 52x52 repeater), so keep workers times that
            within free memory. Workers are spawned, so a script that uses workers > 1
            needs its top-level code under `if __name__ == "__main__":` (notebooks are fine).
            CRASH NOTE: with several busy processes (workers > 1, or separate jobs at
            once), PyMatching 2.3.1 segfaults or aborts at random inside `decode`. It is
            reproducible with stim and pymatching alone, rebuilding a matching graph every
            shot, so it is not this module's doing. Single runs alone have not crashed.
            Until it is fixed, prefer workers=1 and one job at a time.
        chunk: shots per sampling chunk. Each chunk gets its own seed, derived from `seed`,
            so for a given seed the result is the same for any number of workers. Chunks
            also bound memory: a chunk holds chunk x detectors bytes of samples.
        """
        sizes = [chunk] * (shots // chunk) + ([shots % chunk] if shots % chunk else [])
        seeds = ([int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(len(sizes))]
                 if seed is not None else [None] * len(sizes))
        if workers <= 1:
            parts = [self._decode_chunk(n, s) for n, s in zip(sizes, seeds)]
        else:
            # spawn, not fork: forking a process that may hold threads (Jupyter does) is unsafe
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker,
                                     initargs=(str(self.circuit), self.enable_correlations)) as ex:
                parts = list(ex.map(_worker_chunk, sizes, seeds))
        if not parts:
            return np.zeros((0, self.circuit.num_observables), dtype=np.uint8)
        return np.concatenate(parts)


# per-process decoder for sample_and_decode(workers > 1), built once by each worker
_WORKER_DECODER: HeraldDecoder | None = None


def _init_worker(circuit_text: str, enable_correlations: bool) -> None:
    global _WORKER_DECODER
    _WORKER_DECODER = HeraldDecoder(stim.Circuit(circuit_text), enable_correlations)


def _worker_chunk(shots: int, seed: int | None) -> np.ndarray:
    return _WORKER_DECODER._decode_chunk(shots, seed)
