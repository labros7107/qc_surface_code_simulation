"""
Surface-code lattice visualiser.

Draws the stabiliser structure behind a stim surface-code circuit:

* X stabilisers are shaded ``#66B2FF``, Z stabilisers ``#99FF99``;
* data qubits are black dots on the plaquette corners; ancillas are smaller
  dots at the plaquette centres, outlined in black and filled with the colour
  of the stabiliser they measure;
* qubits no CX touches in the syndrome round shown (the seam a split
  switches off, say) are greyed out;
* qubits hit by an injected error (a probability-1 ``X_ERROR``, ``Z_ERROR``,
  ``Y_ERROR``, ``E``/``CORRELATED_ERROR`` or ``PAULI_CHANNEL_1``) are red;
* qubit numbers are optional (``show_numbers=True`` / ``--numbers``).

Rotated and unrotated layouts are both handled; the geometry is read from the
circuit (``QUBIT_COORDS`` plus the ``CX`` couplings), so lattice-surgery
circuits whose checks change between rounds can be drawn one syndrome round at
a time with ``syndrome_round=k``.

Python::

    from visualise_lattice import plot_surface_code
    plot_surface_code("circuits/rotated_z_6x6.stim", show_numbers=True)

Command line::

    python lib/visualise_lattice.py circuits/rotated_z_6x6.stim --numbers -o img/lattice.png
    python lib/visualise_lattice.py --generate rotated -d 5 --numbers
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Wedge

__all__ = ["Lattice", "parse_circuit", "plot_surface_code", "COLOURS"]


COLOURS = {
    "x_stabiliser": "#66B2FF",
    "z_stabiliser": "#99FF99",
    "qubit": "#000000",
    "number": "#FFFFFF",          # on data qubits
    "ancilla_number": "#000000",  # on ancillas (light fill)
    "ancilla_edge": "#000000",
    "error": "#E41A1C",           # qubits hit by an injected error
    "idle_data": "#C4C4C4",       # qubits no gate touches in the round shown
    "idle_ancilla": "#EDEDED",
    "idle_edge": "#A0A0A0",
    "idle_number": "#6E6E6E",
    "outline": "#3A3A3A",
    "coupling": "#555555",
    "observable": "#E41A1C",      # dotted logical-observable lines
}

_MEASURE = {"M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY"}
_RESET_MEASURE = {"MR", "MRZ", "MRX", "MRY"}
_X_BASIS = {"MX", "MRX", "RX"}
_TWO_QUBIT = {"CX", "CNOT", "ZCX"}
_DOTTED = (0, (0.1, 2.0))   # round dots, one dot-width apart (with round caps)
_PAULI_ERROR = {"X_ERROR": "X", "Y_ERROR": "Y", "Z_ERROR": "Z"}
_CORRELATED_ERROR = {"E", "CORRELATED_ERROR", "ELSE_CORRELATED_ERROR"}


def _injected_errors(inst) -> list[tuple[int, str]]:
    """(qubit, Pauli) pairs an instruction applies with certainty.

    Only probability-1 errors count: they are deliberate injections, whereas
    a noise model's small-probability channels would mark every qubit.
    """
    name, args = inst.name, inst.gate_args_copy()
    if name in _PAULI_ERROR and args and args[0] >= 1:
        return [(t.value, _PAULI_ERROR[name]) for t in inst.targets_copy()]
    if name in _CORRELATED_ERROR and args and args[0] >= 1:
        return [(t.value, "X" if t.is_x_target else "Y" if t.is_y_target else "Z")
                for t in inst.targets_copy()]
    if name == "PAULI_CHANNEL_1":
        certain = [p for p, prob in zip("XYZ", args) if prob >= 1]
        return [(t.value, certain[0]) for t in inst.targets_copy()] if certain else []
    return []


# ── circuit parsing ───────────────────────────────────────────────────────────

@dataclass
class Lattice:
    """The qubit layout and stabiliser structure of a surface-code circuit."""

    coords: dict[int, tuple[float, float]]
    data: list[int]
    x_ancillas: list[int]
    z_ancillas: list[int]
    # rounds[k] = {ancilla: [data qubits it couples to in syndrome round k]}
    rounds: list[dict[int, list[int]]] = field(default_factory=list)
    observables: dict[int, list[int]] = field(default_factory=dict)
    # errors[q] = Paulis deliberately injected on qubit q, e.g. {"X"}
    errors: dict[int, set[str]] = field(default_factory=dict)
    layout: str = "unrotated"

    @property
    def ancillas(self) -> list[int]:
        return self.x_ancillas + self.z_ancillas

    def stabilisers(self, syndrome_round: int | None = None) -> dict[int, list[int]]:
        """{ancilla: support}: one round's checks, or every round merged."""
        if syndrome_round is not None:
            if not self.rounds:
                raise ValueError("the circuit has no syndrome rounds")
            return self.rounds[syndrome_round]
        merged: dict[int, list[int]] = {}
        for rnd in self.rounds:
            for anc, support in rnd.items():
                bucket = merged.setdefault(anc, [])
                bucket.extend(q for q in support if q not in bucket)
        return merged


def _load_circuit(circuit):
    """Accept a stim.Circuit, a path to a .stim file, or circuit text."""
    import stim

    if isinstance(circuit, stim.Circuit):
        return circuit
    if isinstance(circuit, (str, os.PathLike)):
        text = os.fspath(circuit)
        if os.path.exists(text):
            return stim.Circuit.from_file(text)
        return stim.Circuit(text)
    raise TypeError(f"cannot read a circuit from {type(circuit).__name__}")


def _record_count(inst) -> int:
    """How many measurement results an instruction appends to the record."""
    name = inst.name
    if name in _MEASURE:
        return len(inst.targets_copy())
    if name == "MPP":
        targets = inst.targets_copy()
        return len(targets) - sum(t.is_combiner for t in targets)
    if name in ("MPAD", "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"):   # one bit per target
        return len(inst.targets_copy())
    return 0


def parse_circuit(circuit) -> Lattice:
    """Read the lattice structure out of a surface-code stim circuit.

    * Ancillas are the qubits measured with a reset (``MR``/``MRX``...). A
      circuit with none (a Qiskit export, say) is read the other way round:
      its final block of measurements is the data readout.
    * An ancilla is X type if it gets an ``H``, is reset/measured in the X
      basis, or controls a ``CX`` onto a data qubit; otherwise it is Z type.
    * The ``CX`` couplings between consecutive ancilla measurements make up
      one syndrome round.
    """
    circuit = _load_circuit(circuit).flattened()
    coords = {int(q): (float(xy[0]), float(xy[1]))
              for q, xy in circuit.get_final_qubit_coordinates().items()}
    if not coords:
        raise ValueError("the circuit declares no QUBIT_COORDS: nothing to draw")

    # pass 1: who is data, who is an ancilla, and of which type
    reset_measured: set[int] = set()
    x_hint: set[int] = set()
    last_readout: set[int] = set()
    in_readout = False
    pairs: list[tuple[int, int]] = []
    errors: dict[int, set[str]] = {}
    for inst in circuit:
        name = inst.name
        for q, pauli in _injected_errors(inst):
            if q in coords:
                errors.setdefault(q, set()).add(pauli)
        qubits = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        if name in _RESET_MEASURE:
            reset_measured.update(qubits)
        if name in _MEASURE:
            if not in_readout:
                last_readout.clear()
            last_readout.update(qubits)
            in_readout = True
        elif name != "TICK":
            in_readout = False
        if name == "H" or name in _X_BASIS:
            x_hint.update(qubits)
        elif name in _TWO_QUBIT:
            pairs.extend(zip(qubits[0::2], qubits[1::2]))

    if reset_measured:
        ancillas = reset_measured & coords.keys()
    else:
        ancillas = coords.keys() - last_readout
    data = coords.keys() - ancillas
    x_hint |= {c for c, t in pairs if c in ancillas and t in data}
    x_anc = {q for q in ancillas if q in x_hint}
    z_anc = ancillas - x_anc

    # pass 2: split the data-ancilla couplings into syndrome rounds
    rounds: list[dict[int, list[int]]] = []
    current: dict[int, list[int]] = {}
    record: list[int | None] = []
    observables: dict[int, list[int]] = {}
    for inst in circuit:
        name = inst.name
        if name == "OBSERVABLE_INCLUDE":
            idx = int(inst.gate_args_copy()[0]) if inst.gate_args_copy() else 0
            for t in inst.targets_copy():
                if t.is_measurement_record_target and -t.value <= len(record):
                    q = record[t.value]
                    if q is not None:
                        observables.setdefault(idx, []).append(q)
            continue
        qubits = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        if name in _TWO_QUBIT:
            for a, b in zip(qubits[0::2], qubits[1::2]):
                anc, dat = (a, b) if a in ancillas else (b, a)
                if anc in ancillas and dat in data:
                    support = current.setdefault(anc, [])
                    if dat not in support:
                        support.append(dat)
        elif name in _MEASURE:
            if current and any(q in ancillas for q in qubits):
                rounds.append(current)
                current = {}
            record.extend(qubits)
        elif (n := _record_count(inst)):
            record.extend([None] * n)
    if current:
        rounds.append(current)

    def by_position(qs):
        return sorted(qs, key=lambda q: (coords[q][1], coords[q][0]))

    lattice = Lattice(
        coords=coords,
        data=by_position(data),
        x_ancillas=by_position(x_anc),
        z_ancillas=by_position(z_anc),
        rounds=rounds,
        observables=observables,
        errors=errors,
    )
    lattice.layout = _detect_layout(lattice)
    return lattice


def _detect_layout(lattice: Lattice) -> str:
    """Rotated checks couple data diagonally, unrotated ones along an axis."""
    diagonal = axial = 0
    for anc, support in lattice.stabilisers().items():
        ax_, ay = lattice.coords[anc]
        for q in support:
            dx, dy = abs(lattice.coords[q][0] - ax_), abs(lattice.coords[q][1] - ay)
            if math.isclose(dx, dy):
                diagonal += 1
            elif dx == 0 or dy == 0:
                axial += 1
    return "rotated" if diagonal > axial else "unrotated"


# ── geometry ──────────────────────────────────────────────────────────────────

def _lattice_unit(lattice: Lattice) -> float:
    """Typical ancilla-to-data distance: every size in the plot scales with it."""
    dists = sorted(
        math.dist(lattice.coords[anc], lattice.coords[q])
        for anc, support in lattice.stabilisers().items() for q in support
    )
    if dists:
        return dists[len(dists) // 2]
    pts = list(lattice.coords.values())
    nonzero = [math.dist(p, q) for i, p in enumerate(pts) for q in pts[i + 1:]
               if math.dist(p, q) > 0]
    return min(nonzero, default=1.0)


def _convex_hull(points):
    """Monotone-chain convex hull, counter-clockwise."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    hull = []
    for seq in (pts, pts[::-1]):
        part = []
        for p in seq:
            while len(part) >= 2 and cross(part[-2], part[-1], p) <= 0:
                part.pop()
            part.append(p)
        hull += part[:-1]
    return hull


def _stabiliser_patch(anc_xy, support_xy, centre, layout, **style):
    """The shape of one stabiliser.

    Weight >= 3: the polygon through its data qubits. Weight 2 (a boundary
    check): a half-disc on the boundary, bulging towards its ancilla, in the
    rotated layout; the triangle through its ancilla in the unrotated one.
    """
    if len(support_xy) >= 3:
        hull = _convex_hull(support_xy)
        if len(hull) >= 3:
            return Polygon(hull, closed=True, **style)
    if len(support_xy) == 2:
        (x1, y1), (x2, y2) = support_xy
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ux, uy = x2 - x1, y2 - y1
        length = math.hypot(ux, uy)
        # normal to the pair pointing at the ancilla (or away from the lattice)
        nx, ny = -uy / length, ux / length
        tx, ty = anc_xy[0] - mx, anc_xy[1] - my
        if abs(tx * nx + ty * ny) < 1e-9:
            tx, ty = mx - centre[0], my - centre[1]
        if tx * nx + ty * ny < 0:
            nx, ny = -nx, -ny
        if layout == "unrotated" and math.dist(anc_xy, (mx, my)) > 1e-9:
            return Polygon([(x1, y1), anc_xy, (x2, y2)], closed=True, **style)
        mid = math.degrees(math.atan2(ny, nx))
        return Wedge((mx, my), length / 2, mid - 90, mid + 90, **style)
    if len(support_xy) == 1:
        (x1, y1), = support_xy
        r = math.dist(anc_xy, (x1, y1)) / 2 or 0.25
        return Circle(((x1 + anc_xy[0]) / 2, (y1 + anc_xy[1]) / 2), r, **style)
    return None


def _along_line(points):
    """Order points along their direction of greatest spread."""
    xs, ys = zip(*points)
    if max(xs) - min(xs) >= max(ys) - min(ys):
        return sorted(points)
    return sorted(points, key=lambda p: (p[1], p[0]))


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_surface_code(
    circuit,
    *,
    show_numbers: bool = False,
    syndrome_round: int | None = 0,
    show_ancillas: bool = True,
    show_couplings: bool = False,
    show_observables: bool = True,
    show_errors: bool = True,
    show_legend: bool = True,
    title: str | None = None,
    transparent: bool = True,
    figsize: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
    save_path: str | os.PathLike | None = None,
    dpi: int = 200,
    show: bool = True,
) -> plt.Figure:
    """Draw the stabiliser structure of a surface-code circuit.

    Parameters
    ----------
    circuit : stim.Circuit, path to a ``.stim`` file, circuit text, or a
        :class:`Lattice` from :func:`parse_circuit`.
    show_numbers : write each qubit's index on it.
    syndrome_round : draw the checks of this syndrome round (default 0, the
        first; negative indices count from the end). Lattice-surgery circuits
        change their checks between rounds, so pick the round to inspect.
        ``None`` overlays every round.
    show_ancillas : draw the ancilla qubits at the plaquette centres, filled
        with their stabiliser's colour.
    show_couplings : draw the CX couplings from each ancilla to its data.
    show_observables : draw each logical observable read out on data qubits
        alone as a dotted line through them; any other observable (a merge
        parity: seam-check outcomes plus split measurements) gets a dotted ring
        round every qubit whose measurement it includes.
    show_errors : colour qubits hit by an injected error red (whichever round
        the error happens in).
    show_legend : add a legend under the lattice.
    title : figure title; none by default.
    transparent : transparent background (default), on screen and in ``save_path``.
    figsize : figure size in inches; ``None`` scales it to the lattice.
    ax : draw into these axes instead of a new figure (nothing is shown).
    save_path : also write the figure to this file.
    dpi : resolution for ``save_path``.
    show : call ``plt.show()`` when drawing into a new figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    lattice = circuit if isinstance(circuit, Lattice) else parse_circuit(circuit)
    coords = lattice.coords
    if not lattice.rounds:
        syndrome_round = None
    stabilisers = lattice.stabilisers(syndrome_round)
    unit = _lattice_unit(lattice)

    xs = [x for x, _ in coords.values()]
    ys = [y for _, y in coords.values()]
    margin = 0.8 * unit
    x_lo, x_hi = min(xs) - margin, max(xs) + margin
    y_lo, y_hi = min(ys) - margin, max(ys) + margin
    centre = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)

    own_figure = ax is None
    if own_figure:
        if figsize is None:
            per_unit = 0.62
            w = min(max((x_hi - x_lo) / unit * per_unit, 4.5), 18)
            h = min(max((y_hi - y_lo) / unit * per_unit, 4.5), 18)
            figsize = (w, h + (0.6 if show_legend else 0))
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    if transparent:
        ax.patch.set_alpha(0)
        if own_figure:
            fig.patch.set_alpha(0)

    ax.set_aspect("equal")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_hi, y_lo)            # stim's y axis points down
    ax.axis("off")

    # stabiliser plaquettes
    x_set = set(lattice.x_ancillas)
    for anc, support in stabilisers.items():
        colour = COLOURS["x_stabiliser"] if anc in x_set else COLOURS["z_stabiliser"]
        patch = _stabiliser_patch(
            coords[anc], [coords[q] for q in support], centre, lattice.layout,
            facecolor=colour, edgecolor=COLOURS["outline"], linewidth=0.8,
            joinstyle="round", zorder=1,
        )
        if patch is not None:
            ax.add_patch(patch)

    if show_couplings:
        for anc, support in stabilisers.items():
            for q in support:
                (x1, y1), (x2, y2) = coords[anc], coords[q]
                ax.plot([x1, x2], [y1, y2], color=COLOURS["coupling"],
                        linewidth=0.8, zorder=2, solid_capstyle="round")

    data_r, anc_r = 0.30 * unit, 0.21 * unit
    anc_edge_width = 1.2

    # logical observables. One read out on data qubits alone (a logical string) is a
    # dotted line through them. Any other, such as a merge parity (seam-check outcomes
    # plus the split measurements of data where cuts cross), is not a string: each
    # qubit whose measurement it includes gets a dotted ring instead.
    obs_handles = []
    if show_observables and lattice.observables:
        data_set, ringed, drew_line = set(lattice.data), set(), False
        for qubits in lattice.observables.values():
            unique = [q for q in dict.fromkeys(qubits) if q in coords]
            if len(unique) >= 2 and all(q in data_set for q in unique):
                ax.plot(*zip(*_along_line([coords[q] for q in unique])),
                        color=COLOURS["observable"], linewidth=4, linestyle=_DOTTED,
                        dash_capstyle="round", zorder=3)
                drew_line = True
            else:
                ringed.update(unique)
        for q in ringed:
            r = data_r if q in data_set else anc_r
            ax.add_patch(Circle(coords[q], r + 0.5 * anc_r, facecolor="none",
                                edgecolor=COLOURS["observable"], linewidth=2.5,
                                linestyle=(0, (1, 1.5)), zorder=5))
        if drew_line:
            plural = "s" if len(lattice.observables) > 1 else ""
            obs_handles.append(Line2D([0], [0], color=COLOURS["observable"], linewidth=4,
                                      linestyle=_DOTTED, dash_capstyle="round",
                                      label=f"Logical observable{plural}"))
        if ringed:
            obs_handles.append(Line2D([0], [0], marker="o", linestyle="", markersize=13,
                                      markerfacecolor="none",
                                      markeredgecolor=COLOURS["observable"],
                                      markeredgewidth=2,
                                      label="Measurement in observable"))

    # qubits: black data on the corners; smaller ancillas in the middle,
    # outlined in black and filled with their stabiliser's colour. Qubits no
    # CX touches in the round shown (e.g. the seam a split switches off) are
    # greyed out; an injected error (red) shows whether idle or not.
    active_ancillas = set(stabilisers)
    active_data = {q for support in stabilisers.values() for q in support}
    if not stabilisers:                     # no couplings at all: nothing is idle
        active_ancillas, active_data = set(lattice.ancillas), set(lattice.data)
    drawn_ancillas = lattice.ancillas if show_ancillas else []
    idle = ({q for q in lattice.data if q not in active_data}
            | {q for q in drawn_ancillas if q not in active_ancillas})
    errored = set(lattice.errors) if show_errors else set()

    nodes = []                              # (qubit, radius, number colour)
    for q in lattice.data:
        if q in errored:
            fill, number = COLOURS["error"], COLOURS["number"]
        elif q in idle:
            fill, number = COLOURS["idle_data"], COLOURS["idle_number"]
        else:
            fill, number = COLOURS["qubit"], COLOURS["number"]
        ax.add_patch(Circle(coords[q], data_r, facecolor=fill,
                            edgecolor="none", zorder=4))
        nodes.append((q, data_r, number))
    for q in drawn_ancillas:
        edge = COLOURS["ancilla_edge"]
        if q in errored:
            fill, number = COLOURS["error"], COLOURS["number"]
        elif q in idle:
            fill, edge = COLOURS["idle_ancilla"], COLOURS["idle_edge"]
            number = COLOURS["idle_number"]
        else:
            fill = COLOURS["x_stabiliser"] if q in x_set else COLOURS["z_stabiliser"]
            number = COLOURS["ancilla_number"]
        ax.add_patch(Circle(coords[q], anc_r, facecolor=fill, edgecolor=edge,
                            linewidth=anc_edge_width, zorder=4))
        nodes.append((q, anc_r, number))
    shown_errors = errored & ({*lattice.data} | {*drawn_ancillas})

    if title:
        ax.set_title(title, fontsize=13, pad=10)

    if show_legend:
        size = 10
        handles = [
            Patch(facecolor=COLOURS["x_stabiliser"], edgecolor=COLOURS["outline"],
                  label="X stabiliser"),
            Patch(facecolor=COLOURS["z_stabiliser"], edgecolor=COLOURS["outline"],
                  label="Z stabiliser"),
            Line2D([0], [0], marker="o", linestyle="", markersize=size,
                   markerfacecolor=COLOURS["qubit"], markeredgecolor="none",
                   label="Data qubit"),
        ]
        for kind, members in (("X", lattice.x_ancillas), ("Z", lattice.z_ancillas)):
            if any(q in active_ancillas for q in members if q in set(drawn_ancillas)):
                handles.append(Line2D(
                    [0], [0], marker="o", linestyle="",
                    markersize=size * anc_r / data_r,
                    markerfacecolor=COLOURS[f"{kind.lower()}_stabiliser"],
                    markeredgecolor=COLOURS["ancilla_edge"],
                    markeredgewidth=anc_edge_width, label=f"{kind} ancilla"))
        if idle:
            handles.append(Line2D([0], [0], marker="o", linestyle="", markersize=size,
                                  markerfacecolor=COLOURS["idle_data"],
                                  markeredgecolor="none", label="Idle qubit"))
        if shown_errors:
            paulis = sorted(set().union(*(lattice.errors[q] for q in shown_errors)))
            handles.append(Line2D([0], [0], marker="o", linestyle="", markersize=size,
                                  markerfacecolor=COLOURS["error"],
                                  markeredgecolor="none",
                                  label=f"{'/'.join(paulis)} error"))
        handles += obs_handles
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                  ncol=len(handles) if len(handles) <= 5 else math.ceil(len(handles) / 2),
                  frameon=False, fontsize=10,
                  handlelength=1.6, columnspacing=1.6)

    if own_figure:
        fig.tight_layout()

    # numbers go on last, sized to the circles at the final scale
    if show_numbers:
        ax.apply_aspect()
        fig.canvas.draw()
        p0, p1 = ax.transData.transform([(0, 0), (unit, 0)])
        points_per_unit = abs(p1[0] - p0[0]) * 72 / fig.dpi / unit
        for q, r, colour in nodes:
            diameter = 2 * r * points_per_unit
            if r == anc_r:                     # room left inside the outline
                diameter -= anc_edge_width
            digits = len(str(q))
            fontsize = min(0.5 * diameter, 0.8 * diameter / (0.68 * digits))
            ax.text(*coords[q], str(q), ha="center", va="center",
                    fontsize=fontsize, color=colour,
                    fontweight="bold", zorder=5)

    if save_path is not None:
        fig.savefig(os.fspath(save_path), dpi=dpi, bbox_inches="tight", transparent=transparent)
    if own_figure and show:
        plt.show()
    return fig


# ── command line ──────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Draw the stabiliser structure of a surface-code stim circuit.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("circuit", nargs="?", help="path to a .stim file")
    source.add_argument("--generate", choices=("rotated", "unrotated"),
                        help="draw a stim-generated memory circuit instead")
    parser.add_argument("-d", "--distance", type=int, default=3,
                        help="code distance for --generate (default 3)")
    parser.add_argument("-n", "--numbers", action="store_true",
                        help="label every qubit with its index")
    parser.add_argument("-r", "--round", type=int, default=0,
                        help="syndrome round to draw (default 0; negative counts from the end)")
    parser.add_argument("--all-rounds", action="store_true",
                        help="overlay the checks of every round")
    parser.add_argument("--no-ancillas", action="store_true", help="hide ancilla qubits")
    parser.add_argument("--couplings", action="store_true", help="draw CX couplings")
    parser.add_argument("--no-observables", action="store_true",
                        help="hide the logical observables (dotted lines and rings)")
    parser.add_argument("--no-errors", action="store_true",
                        help="do not mark injected errors in red")
    parser.add_argument("--no-legend", action="store_true", help="hide the legend")
    parser.add_argument("--title", default=None, help="figure title (none by default)")
    parser.add_argument("--opaque", action="store_true",
                        help="white background instead of transparent")
    parser.add_argument("-o", "--output", default=None,
                        help="save to this file instead of opening a window")
    args = parser.parse_args(argv)

    if args.generate:
        import stim
        circuit = stim.Circuit.generated(f"surface_code:{args.generate}_memory_z",
                                         distance=args.distance, rounds=1)
    else:
        circuit = args.circuit

    plot_surface_code(
        circuit,
        show_numbers=args.numbers,
        syndrome_round=None if args.all_rounds else args.round,
        show_ancillas=not args.no_ancillas,
        show_couplings=args.couplings,
        show_observables=not args.no_observables,
        show_errors=not args.no_errors,
        show_legend=not args.no_legend,
        title=args.title,
        transparent=not args.opaque,
        save_path=args.output,
        show=args.output is None,
    )
    if args.output:
        print(f"saved {args.output}")


if __name__ == "__main__":
    main()
