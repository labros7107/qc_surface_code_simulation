"""
Lattice visualiser for surface-code circuits.

Draws the qubit lattice behind a stim circuit: data qubits, X/Z stabiliser
ancillas, the stabiliser plaquettes they measure, the CX couplings between
them, deterministically injected errors (X_ERROR/Z_ERROR/DEPOLARIZE of
probability 1), the qubits a lattice-surgery split detaches (the ``I`` lines
the split circuits carry) and the logical observables.

Both code layouts are supported and auto-detected:

* **unrotated** - data sit on every site with ``x + y`` even, each ancilla
  couples the four data at compass offsets, so its plaquette is a diamond;
* **rotated** - data sit on a single parity sublattice, each ancilla couples
  the four data diagonally around it, so its plaquette is a square.

The couplings decide when the geometry is ambiguous: an ancilla whose data
offsets are all ``(|dx|, |dy|) == (1, 1)`` is a rotated check, one whose
offsets are ``(1, 0)`` / ``(0, 1)`` is an unrotated check.

Public entry point: :func:`plot_surface_code`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon

__all__ = ["plot_surface_code", "parse_circuit", "Lattice"]


# ── colours ───────────────────────────────────────────────────────────────────

COL = dict(
    x_face="#B5D4F4",   # light blue - X plaquettes
    x_edge="#378ADD",
    z_face="#9FE1CB",   # light teal - Z plaquettes
    z_edge="#1D9E75",
    data="white",
    data_ec="#444441",
    x_anc="#E6F1FB",
    x_anc_ec="#378ADD",
    z_anc="#E1F5EE",
    z_anc_ec="#1D9E75",
    err_x="#F7C1C1",
    err_x_ec="#A32D2D",
    err_z="#C0DD97",
    err_z_ec="#3B6D11",
    coupling="#888780",
    seam="#FF28E6",
    obs=("#A32D2D", "#2D5AA3", "#8B2DA3", "#2DA38B"),
)


# ── parsing ───────────────────────────────────────────────────────────────────

@dataclass
class Lattice:
    """Everything the plot needs, extracted from a stim circuit."""

    coords: dict[int, tuple[float, float]] = field(default_factory=dict)
    data: list[int] = field(default_factory=list)
    x_ancillas: list[int] = field(default_factory=list)
    z_ancillas: list[int] = field(default_factory=list)
    coupled: dict[int, list[int]] = field(default_factory=dict)
    x_errors: set[int] = field(default_factory=set)
    z_errors: set[int] = field(default_factory=set)
    observables: dict[int, list[int]] = field(default_factory=dict)
    obs_basis: dict[int, str] = field(default_factory=dict)
    seam: set[int] = field(default_factory=set)
    layout: str = "unrotated"

    @property
    def ancillas(self) -> list[int]:
        return self.x_ancillas + self.z_ancillas

    def title(self) -> str:
        return f"{self.layout.capitalize()} Surface Code Lattice"


def _load_circuit(circuit):
    """Accept a stim.Circuit, a path to a .stim file, or circuit text."""
    import stim

    if isinstance(circuit, stim.Circuit):
        return circuit
    if isinstance(circuit, (str, os.PathLike)):
        path = os.fspath(circuit)
        if os.path.exists(path):
            return stim.Circuit.from_file(path)
        return stim.Circuit(path)          # treat it as circuit text
    raise TypeError(f"cannot read a circuit from {type(circuit).__name__}")


def _qubit_coords(circuit) -> dict[int, tuple[float, float]]:
    """{qubit: (x, y)} from the circuit's QUBIT_COORDS declarations."""
    try:
        raw = circuit.get_final_qubit_coordinates()
    except AttributeError:                  # very old stim: parse the text
        raw = {}
        for m in re.finditer(r"QUBIT_COORDS\(([-\d.]+),\s*([-\d.]+)\)([\d\s]*)",
                             str(circuit)):
            for q in map(int, m.group(3).split()):
                raw[q] = (float(m.group(1)), float(m.group(2)))
    return {int(q): (float(xy[0]), float(xy[1])) for q, xy in raw.items()}


def parse_circuit(circuit) -> Lattice:
    """Extract the lattice structure of a surface-code stim circuit.

    Ancillas are the qubits that are reset-and-measured (``MR``/``MRX``/
    ``MRZ``).  A circuit with no such resets - a Qiskit-style export, say -
    is read the other way round: its trailing block of measurements holds the
    data qubits and everything else is an ancilla.  Remaining qubits that
    carry coordinates are data, including qubits that appear only in ``I``
    lines, which the lattice-surgery circuits use to mark detached seam
    qubits.

    Ancilla type comes from whichever signal the circuit provides: ``H``
    targets, X-basis (``MX``/``MRX``) measurements, or appearing as the
    control of a data coupling.  Data-to-ancilla couplings are collected from
    the ``CX`` pairs of every round, so a split circuit shows the full extent
    of each check across all of its phases.
    """
    circuit = _load_circuit(circuit)
    coords = _qubit_coords(circuit)

    mr: set[int] = set()
    h_targets: set[int] = set()
    x_measured: set[int] = set()
    trailing: set[int] = set()      # qubits of the last run of measurements
    in_readout = False              # ... which a following measurement extends
    identity: set[int] = set()
    x_errors: set[int] = set()
    z_errors: set[int] = set()
    coupled_pairs: list[tuple[int, int]] = []
    record: list[tuple[int, str]] = []       # (qubit, measurement basis)
    observables: dict[int, list[int]] = {}
    obs_basis: dict[int, str] = {}

    for inst in circuit.flattened():
        name = inst.name
        args = inst.gate_args_copy()
        if name == "OBSERVABLE_INCLUDE":
            obs_idx = int(args[0]) if args else 0
            for t in inst.targets_copy():
                # stim stores measurement-record offsets as negative ints (rec[-1] -> -1)
                if t.is_measurement_record_target and t.value >= -len(record):
                    q, basis = record[t.value]
                    observables.setdefault(obs_idx, []).append(q)
                    obs_basis.setdefault(obs_idx, basis)
            continue
        targets = [t for t in inst.targets_copy() if not t.is_measurement_record_target]
        qubits = [int(t.value) for t in targets]
        if name.startswith("MR"):
            mr.update(qubits)
        if name.startswith("M"):
            basis = "X" if "X" in name else ("Y" if "Y" in name else "Z")
            record.extend((q, basis) for q in qubits)
            if basis == "X":
                x_measured.update(qubits)
            if not in_readout:      # a new readout block replaces the old one
                trailing.clear()
            trailing.update(qubits)
            in_readout = True
        elif name != "TICK":        # gates and annotations end a readout block
            in_readout = False
        if name == "H":
            h_targets.update(qubits)
        elif name == "I":
            identity.update(qubits)
        elif name in ("X_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"):
            if args and args[0] >= 1.0:       # deterministic injection
                (x_errors if name == "X_ERROR" else z_errors).update(qubits)
                if name == "DEPOLARIZE2":
                    z_errors.update(qubits)
        elif name in ("CX", "CNOT"):
            coupled_pairs.extend(zip(qubits[0::2], qubits[1::2]))

    if mr:
        ancillas = set(mr)
        data_qs = {q for q in coords if q not in ancillas}
    else:
        # no resets anywhere (Qiskit-style exports): the lattice is read out
        # last, so the trailing run of measurements holds the data qubits
        data_qs = trailing & set(coords)
        ancillas = {q for q in coords if q not in data_qs}
    controls = {a for a, _ in coupled_pairs}
    x_ancillas = {q for q in ancillas
                  if q in h_targets or q in x_measured or q in controls}
    z_ancillas = {q for q in ancillas if q not in x_ancillas}
    data = [q for q in coords if q in data_qs]

    coupled: dict[int, list[int]] = {}
    for a, b in coupled_pairs:
        if a in ancillas and b not in ancillas:
            coupled.setdefault(a, [])
            if b not in coupled[a]:
                coupled[a].append(b)
        elif b in ancillas and a not in ancillas:
            coupled.setdefault(b, [])
            if a not in coupled[b]:
                coupled[b].append(a)

    lattice = Lattice(
        coords=coords,
        data=sorted(data, key=lambda q: (coords[q][1], coords[q][0])),
        x_ancillas=sorted(x_ancillas, key=lambda q: (coords[q][1], coords[q][0])),
        z_ancillas=sorted(z_ancillas, key=lambda q: (coords[q][1], coords[q][0])),
        coupled=coupled,
        x_errors=x_errors & set(coords),
        z_errors=z_errors & set(coords),
        observables=observables,
        obs_basis=obs_basis,
        seam=identity & set(coords),
    )
    lattice.layout = _detect_layout(lattice)
    return lattice


def _detect_layout(lattice: Lattice) -> str:
    """Rotated checks couple data diagonally, unrotated ones along an axis."""
    diagonal = compass = 0
    for anc, neighbours in lattice.coupled.items():
        ax, ay = lattice.coords[anc]
        for d in neighbours:
            dx, dy = abs(lattice.coords[d][0] - ax), abs(lattice.coords[d][1] - ay)
            if dx == dy:
                diagonal += 1
            elif dx == 0 or dy == 0:
                compass += 1
    if not lattice.coupled:
        # no couplings to judge by: fall back on the data sublattice
        parities = {(int(round(x)) % 2, int(round(y)) % 2)
                    for x, y in (lattice.coords[q] for q in lattice.data)}
        return "rotated" if len(parities) == 1 else "unrotated"
    return "rotated" if diagonal > compass else "unrotated"


# ── geometry helpers ──────────────────────────────────────────────────────────

def _convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Monotone-chain convex hull (counter-clockwise)."""
    pts = sorted(set((round(float(x), 6), round(float(y), 6)) for x, y in points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _plaquette_polygon(
    neighbours: list[tuple[float, float]], half_width: float = 0.22
) -> list[tuple[float, float]] | None:
    """The stabiliser patch of a check: the hull of its data qubits.

    A weight-2 check sits on a patch boundary where its hull is degenerate, so
    it is drawn as a sliver: the segment between its two data, thickened.
    """
    pts = [(float(x), float(y)) for x, y in neighbours]
    if len(pts) >= 3:
        return _convex_hull(pts)
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length == 0:
            return None
        nx, ny = -dy / length * half_width, dx / length * half_width
        return [(x1 + nx, y1 + ny), (x2 + nx, y2 + ny),
                (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)]
    return None


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_surface_code(
    circuit,
    *,
    title: str | None = None,
    basis: str | None = None,
    figsize: tuple[float, float] = (9, 9),
    show_qubit_labels: bool = True,
    show_couplings: bool = True,
    show_plaquettes: bool = True,
    show_observable: bool = True,
    show_seam: bool = True,
    show_legend: bool = True,
    save_path: str | os.PathLike | None = None,
    dpi: int = 150,
    close: bool = False,
) -> plt.Figure:
    """Draw the lattice of a rotated or unrotated surface-code circuit.

    Parameters
    ----------
    circuit : stim.Circuit, str or os.PathLike
        The circuit, a path to a ``.stim`` file, or circuit text.
    title : str or None
        Figure title; defaults to "<layout> Surface Code Lattice".
    basis : str or None
        Basis the observables are measured in, used for the legend. Detected
        from the circuit if not given.
    figsize, dpi : figure size and raster resolution for ``save_path``.
    show_qubit_labels : annotate every qubit with its index.
    show_couplings : draw the CX couplings between data and ancillas.
    show_plaquettes : shade the X and Z stabiliser patches.
    show_observable : draw each logical observable through its data qubits.
    show_seam : highlight qubits a split detaches (``I`` lines).
    show_legend : add the legend.
    save_path : save the figure there as well as returning it.
    close : close the figure before returning (handy in loops).

    Returns
    -------
    matplotlib.figure.Figure
    """
    lattice = parse_circuit(circuit)
    if not lattice.coords:
        raise ValueError("the circuit declares no QUBIT_COORDS, nothing to draw")

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")
    ax.set_title(title or lattice.title(), fontsize=14, fontweight="bold", pad=14)
    ax.axis("off")
    ax.invert_yaxis()                       # y grows downwards, as in stim

    xs = [xy[0] for xy in lattice.coords.values()]
    ys = [xy[1] for xy in lattice.coords.values()]
    margin = 0.7
    ax.set_xlim(min(xs) - margin, max(xs) + margin)
    ax.set_ylim(max(ys) + margin, min(ys) - margin)

    # stabiliser plaquettes ───────────────────────────────────────────────────
    if show_plaquettes:
        for ancillas, face, edge in (
            (lattice.x_ancillas, COL["x_face"], COL["x_edge"]),
            (lattice.z_ancillas, COL["z_face"], COL["z_edge"]),
        ):
            for anc in ancillas:
                polygon = _plaquette_polygon(
                    [lattice.coords[q] for q in lattice.coupled.get(anc, [])]
                )
                if polygon:
                    ax.add_patch(Polygon(polygon, closed=True, facecolor=face,
                                         edgecolor=edge, linewidth=0.8,
                                         alpha=0.55, zorder=1))

    # CX couplings ────────────────────────────────────────────────────────────
    if show_couplings:
        for anc, neighbours in lattice.coupled.items():
            ax_x, ax_y = lattice.coords[anc]
            for q in neighbours:
                qx, qy = lattice.coords[q]
                ax.plot([ax_x, qx], [ax_y, qy], color=COL["coupling"],
                        linewidth=0.9, alpha=0.55, zorder=2,
                        solid_capstyle="round")

    # logical observables ─────────────────────────────────────────────────────
    if show_observable:
        for obs_idx, qubits in sorted(lattice.observables.items()):
            points = [lattice.coords[q] for q in qubits if q in lattice.coords]
            if len(points) < 2:
                continue
            color = COL["obs"][obs_idx % len(COL["obs"])]
            ax.plot([p[0] for p in points], [p[1] for p in points], color=color,
                    linewidth=3.5, linestyle="--", zorder=3, alpha=0.85,
                    solid_capstyle="round")

    # qubits ──────────────────────────────────────────────────────────────────
    node_r, sq_h, dia_h = 0.18, 0.17, 0.20

    def label(q, x, y, color="black"):
        if show_qubit_labels:
            ax.text(x, y, str(q), ha="center", va="center", fontsize=7,
                    color=color, fontweight="bold", zorder=6, fontfamily="monospace")

    for q in lattice.data:
        x, y = lattice.coords[q]
        has_x, has_z = q in lattice.x_errors, q in lattice.z_errors
        face = COL["err_x"] if has_x else (COL["err_z"] if has_z else COL["data"])
        edge = COL["err_x_ec"] if has_x else (COL["err_z_ec"] if has_z else COL["data_ec"])
        if show_seam and q in lattice.seam:
            edge, lw = COL["seam"], 2.0
        else:
            lw = 1.8 if (has_x or has_z) else 1.0
        ax.add_patch(plt.Circle((x, y), node_r, facecolor=face, edgecolor=edge,
                                linewidth=lw, zorder=4))
        label(q, x, y, color=COL["err_x_ec"] if has_x else
              (COL["err_z_ec"] if has_z else "black"))

    def diamond(x, y):
        return [(x, y - dia_h), (x + dia_h, y), (x, y + dia_h), (x - dia_h, y)]

    for ancillas, face, edge, glyph in (
        (lattice.x_ancillas, COL["x_anc"], COL["x_anc_ec"], "square"),
        (lattice.z_ancillas, COL["z_anc"], COL["z_anc_ec"], "diamond"),
    ):
        for q in ancillas:
            x, y = lattice.coords[q]
            if glyph == "square":
                ax.add_patch(FancyBboxPatch((x - sq_h, y - sq_h), 2 * sq_h, 2 * sq_h,
                                            boxstyle="square,pad=0", facecolor=face,
                                            edgecolor=edge, linewidth=1.0, zorder=4))
            else:
                ax.add_patch(Polygon(diamond(x, y), closed=True, facecolor=face,
                                     edgecolor=edge, linewidth=1.0, zorder=4))
            label(q, x, y, color=edge)

    # legend ──────────────────────────────────────────────────────────────────
    if show_legend:
        handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=COL["data"],
                   markeredgecolor=COL["data_ec"], markersize=11,
                   label="Data qubit", markeredgewidth=1),
            Line2D([0], [0], marker="s", color="w", markerfacecolor=COL["x_anc"],
                   markeredgecolor=COL["x_anc_ec"], markersize=11,
                   label="X ancilla", markeredgewidth=1),
            Line2D([0], [0], marker="D", color="w", markerfacecolor=COL["z_anc"],
                   markeredgecolor=COL["z_anc_ec"], markersize=11,
                   label="Z ancilla", markeredgewidth=1),
            mpatches.Patch(facecolor=COL["x_face"], edgecolor=COL["x_edge"],
                           label="X stabiliser"),
            mpatches.Patch(facecolor=COL["z_face"], edgecolor=COL["z_edge"],
                           label="Z stabiliser"),
        ]
        if lattice.x_errors or lattice.z_errors:
            handles.append(Line2D([0], [0], marker="o", color="w",
                                  markerfacecolor=COL["err_x"],
                                  markeredgecolor=COL["err_x_ec"], markersize=11,
                                  label="Injected error", markeredgewidth=1.5))
        if show_seam and lattice.seam:
            handles.append(Line2D([0], [0], marker="o", color="w",
                                  markerfacecolor=COL["data"],
                                  markeredgecolor=COL["seam"], markersize=11,
                                  label="Split seam qubit", markeredgewidth=2))
        if show_observable:
            for obs_idx in sorted(lattice.observables):
                obs_basis = basis or lattice.obs_basis.get(obs_idx, "Z")
                handles.append(Line2D([0], [0], color=COL["obs"][obs_idx % len(COL["obs"])],
                                      linewidth=2.5, linestyle="--",
                                      label=f"Logical {obs_basis} observable {obs_idx}"))
        ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.92,
                  edgecolor="#ccc", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)

    fig.tight_layout()
    if save_path:
        fig.savefig(os.fspath(save_path), dpi=dpi, bbox_inches="tight")
        print(f"saved {save_path}")
    else:
        plt.show()
    if close:
        plt.close(fig)
    return fig


# ── demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        import stim
    except ImportError:                     # pragma: no cover
        raise SystemExit("install stim first:  uv add stim")

    for name, distance in (("rotated", 3), ("unrotated", 3)):
        demo = stim.Circuit.generated(
            f"surface_code:{name}_memory_z", distance=distance, rounds=2,
            after_clifford_depolarization=0.0,
        )
        plot_surface_code(
            demo,
            title=f"Distance-{distance} {name.capitalize()} Surface Code",
            save_path=f"img/lattice_{name}_d{distance}.png",
        )
