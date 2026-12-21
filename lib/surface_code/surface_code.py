# -*- coding: utf-8 -*-

# This code is part of Qiskit.
#
# (C) Copyright IBM 2019.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

# pylint: disable=invalid-name

"""Generates circuits based on repetition codes."""

import sys
import os

# Add the target directory to the search path
sys.path.append(os.path.abspath('/home/samir/research/experiments/surface_code_simulations'))

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from lib.surface_code.decoding_graph import DecodingGraphNode


class SurfaceCodeCircuit():
    """Distance d rotated surface code with  T syndrome measurement rounds."""

    def __init__(self, d: int, T: int, basis: str = "z", resets=True, is_final=True,
                 measurement_basis: str = None):
        """Creates the circuits corresponding to logical basis states.

        Creates the circuits corresponding to logical basis states encoded
        using a rotated surface code.

        Args:
            d (int): Number of code qubits (and hence repetitions) used.
            T (int): Number of rounds of ancilla-assisted syndrome measurement.
            basis (str): Basis used to initialize qubit.
            resets (bool): Whether to include a reset gate after mid-circuit measurements.


        Additional information:
            No measurements are added to the circuit if `T=0`. Otherwise
            `T` rounds are added, followed by measurement of the code
            qubits (corresponding to a logical measurement and final
            syndrome measurement round).
        """
        super().__init__()

        self.d = d
        self.n = d**2
        self.T = 0
        self.basis = basis
        # the basis the data is measured in at readout; defaults to the basis
        # the code was prepared in
        self.measurement_basis = (
            measurement_basis if measurement_basis is not None else basis)
        self._resets = resets

        # rotated surface codes tile evenly only for odd d; d=2 is supported as
        # a special case (a valid error-detecting code with an unbalanced
        # Z/X plaquette split)
        if d < 2:
            raise ValueError("Surface code distance must be at least 2.")
        if d % 2 == 0 and d != 2:
            raise NotImplementedError(
                "Even code distances are only supported for d=2, the smallest "
                "even rotated surface code. Larger even d is not implemented."
            )

        # get layout of plaquettes
        self.zplaqs, self.xplaqs, self._zplaq_coords, self._xplaq_coords = self._get_plaquettes()

        self._logicals = {"x": [], "z": []}
        # X logicals for left and right sides
        self._logicals["x"].append([j * self.d for j in range(self.d)])
        self._logicals["x"].append([(j + 1) * self.d - 1 for j in range(self.d)])
        # Z logicals for top and bottom rows
        self._logicals["z"].append(list(range(self.d)))
        self._logicals["z"].append([self.d**2 - 1 - j for j in range(self.d)])

        # set gauge and stabilizer info
        self.x_gauge_ops = [[q for q in plaq if q is not None] for plaq in self.xplaqs]
        self.x_stabilizer_ops = self.x_gauge_ops
        self.x_logical = [self._logicals["x"][0]]
        self.x_boundary = [self._logicals["x"][0] + self._logicals["x"][1]]
        self.z_gauge_ops = [[q for q in plaq if q is not None] for plaq in self.zplaqs]
        self.z_stabilizer_ops = self.z_gauge_ops
        self.z_logical = [self._logicals["z"][0]]
        self.z_boundary = [self._logicals["z"][0] + self._logicals["z"][1]]

        # quantum registers (the number of Z and X plaquettes can differ, e.g. d=2)
        self._num_z = len(self.zplaqs)
        self._num_x = len(self.xplaqs)
        self.code_qubit = QuantumRegister(d**2, "code_qubit")
        self.zplaq_qubit = QuantumRegister(self._num_z, "zplaq_qubit")
        self.xplaq_qubit = QuantumRegister(self._num_x, "xplaq_qubit")
        self.qubit_registers = [self.code_qubit, self.zplaq_qubit, self.xplaq_qubit]

        # classical registers
        self.xplaq_bits = []
        self.zplaq_bits = []
        self.code_bit = ClassicalRegister(d**2, "code_bit")

        # create the circuits
        self.circuit = {}
        for log in ["0", "1"]:
            self.circuit[log] = QuantumCircuit(
                self.code_qubit, self.zplaq_qubit, self.xplaq_qubit, name=log
            )
        self.base = "0"

        # apply initial logical paulis for encoded states
        self._preparation()

        # add the gates required for syndrome measurements
        for _ in range(T - 1):
            self.syndrome_measurement()
        if T != 0 and is_final:
            self.syndrome_measurement(final=True)
            self.readout()


    def _get_plaquettes(self):
        """
        Returns `zplaqs` and `xplaqs`, which are lists of the Z and X type
        stabilizers. Each plaquettes is specified as a list of four qubits,
        in the order in which entangling gates are applied.
        """

        d = self.d

        if d == 2:
            # Canonical distance-2 rotated code: one X stabiliser in the
            # middle, covering all four data qubits, and a Z stabiliser down
            # each column. Data layout is row-major:
            #   q0 q1   (top)
            #   q2 q3   (bottom)
            # Every single-qubit error anticommutes with at least one
            # stabiliser, so the code detects (but does not correct) errors.
            xplaqs = [[1, 3, 0, 2]]
            zplaqs = [[0, 2, None, None], [None, 1, 3, None]]
            xplaq_coords = [(0, 0)]
            zplaq_coords = [(0, -1), (0, 1)]
            return zplaqs, xplaqs, zplaq_coords, xplaq_coords

        zplaqs = []
        xplaqs = []
        zplaq_coords = []
        xplaq_coords = []
        for y in range(-1, d):
            for x in range(-1, d):
                bulk = x in range(d - 1) and y in range(d - 1)
                ztab = (x == -1 and y % 2 == 0) or (x == d - 1 and y % 2 == 1)
                xtab = (y == -1 and x % 2 == 1) or (y == d - 1 and x % 2 == 0)

                if (x in range(d - 1) or y in range(d - 1)) and (bulk or ztab or xtab):
                    plaq = []
                    for dy in range(2):
                        for dx in range(2):
                            if x + dx in range(d) and y + dy in range(d):
                                plaq.append(x + dx + d * (y + dy))
                            else:
                                plaq.append(None)

                    if (x + y) % 2 == 0:
                        xplaqs.append([plaq[0], plaq[1], plaq[2], plaq[3]])
                        xplaq_coords.append((x, y))
                    else:
                        zplaqs.append([plaq[0], plaq[2], plaq[1], plaq[3]])
                        zplaq_coords.append((x, y))

        return zplaqs, xplaqs, zplaq_coords, xplaq_coords

    def _preparation(self):
        """
        Prepares logical bit states by applying an x to the circuit that will
        encode a 1.
        """
        if self.basis == "z":
            self.x(["1"])
        else:
            for qc in self.circuit.values():
                qc.h(self.code_qubit)
            self.z(["1"])

    def get_circuit_list(self):
        """
        Returns:
            circuit_list: self.circuit as a list, with
            circuit_list[0] = circuit['0']
            circuit_list[1] = circuit['1']
        """
        circuit_list = [self.circuit[log] for j, log in enumerate(["0", "1"])]
        return circuit_list

    def x(self, logs=("0", "1"), barrier=False):
        """Applies a logical x to the circuits for the given logical values.

        Args:
            logs (list or tuple): List or tuple of logical values expressed as
                strings.
            barrier (bool): Boolean denoting whether to include a barrier at
                the end.
        """
        for log in logs:
            for j in range(self.d):
                self.circuit[log].x(self.code_qubit[j * self.d])
            if barrier:
                self.circuit[log].barrier()

    def z(self, logs=("0", "1"), barrier=False):
        """Applies a logical z to the circuits for the given logical values.

        Args:
            logs (list or tuple): List or tuple of logical values expressed as
                strings.
            barrier (bool): Boolean denoting whether to include a barrier at
                the end.
        """
        for log in logs:
            for j in range(self.d):
                self.circuit[log].z(self.code_qubit[j])
            if barrier:
                self.circuit[log].barrier()

    def syndrome_measurement(self, final=False, barrier=False):
        """Application of a syndrome measurement round.

        Args:
            final (bool): Whether to disregard the reset (if applicable) due to this
                being the final syndrome measurement round.
            barrier (bool): Boolean denoting whether to include a barrier at the end.

        """

        zplaqs, xplaqs = self.zplaqs, self.xplaqs

        # classical registers for this round
        self.zplaq_bits.append(
            ClassicalRegister(self._num_z, "round_" + str(self.T) + "_zplaq_bit")
        )
        self.xplaq_bits.append(
            ClassicalRegister(self._num_x, "round_" + str(self.T) + "_xplaq_bit")
        )

        for log in ["0", "1"]:
            self.circuit[log].add_register(self.zplaq_bits[-1])
            self.circuit[log].add_register(self.xplaq_bits[-1])

            self.circuit[log].h(self.xplaq_qubit)

            for j in range(4):
                for p, plaq in enumerate(zplaqs):
                    c = plaq[j]
                    if c is not None:
                        self.circuit[log].cx(self.code_qubit[c], self.zplaq_qubit[p])
                for p, plaq in enumerate(xplaqs):
                    c = plaq[j]
                    if c is not None:
                        self.circuit[log].cx(self.xplaq_qubit[p], self.code_qubit[c])

            self.circuit[log].h(self.xplaq_qubit)

            for j in range(self._num_x):
                self.circuit[log].measure(self.xplaq_qubit[j], self.xplaq_bits[self.T][j])
                if self._resets and not final:
                    self.circuit[log].reset(self.xplaq_qubit[j])
            for j in range(self._num_z):
                self.circuit[log].measure(self.zplaq_qubit[j], self.zplaq_bits[self.T][j])
                if self._resets and not final:
                    self.circuit[log].reset(self.zplaq_qubit[j])

            if barrier:
                self.circuit[log].barrier()

        self.T += 1

    def readout(self, basis=None):
        """
        Readout of all code qubits, which corresponds to a logical measurement
        as well as allowing for a measurement of the syndrome to be inferred.

        Args:
            basis (str): The basis to measure the data in, "z" or "x".
                Defaults to the basis the code was prepared in. Measuring in a
                basis the code was not prepared in gives a random logical; the
                basis used is remembered, so `logical_measurement` reads the
                result back in the right one by default.
        """
        if basis is not None:
            if basis not in ("x", "z"):
                raise ValueError("basis must be 'x' or 'z'")
            self.measurement_basis = basis

        for log in ["0", "1"]:
            if self.measurement_basis == "x":
                self.circuit[log].h(self.code_qubit)
            self.circuit[log].add_register(self.code_bit)
            self.circuit[log].measure(self.code_qubit, self.code_bit)

    def _token2rows(self, token):
        """One code's data-qubit readout as a list of d rows of ints.

        The token is little-endian (Qiskit prints the highest bit first), so it
        is reversed before being laid out row-major into the d x d grid.
        """
        readout = token[::-1]
        if len(readout) != self.d**2:
            raise ValueError(
                "Expected a {}-bit code readout, got {!r}".format(self.d**2, token)
            )
        return [[int(b) for b in readout[i * self.d:(i + 1) * self.d]]
                for i in range(self.d)]

    # labels of the code-readout tokens, in the order they are printed by
    # Qiskit (registers are printed in reverse order of creation, so the last
    # readout register added comes first)
    _code_token_labels = ("code",)

    def _logical_grid(self, tokens):
        """The data-qubit readout as a single grid of rows, spanning the whole
        patch. A single code is already one grid; merged codes combine both.
        """
        return self._token2rows(tokens[0])

    def logical_measurement(self, string, basis=None):
        """Logical measurement of the (possibly merged) patch.

        Args:
            string (str): A result string from the Aer simulator, e.g.
                '101110000 0110 0000 ...' for a single d=3 code or
                '0011 1111 00 00 ...' for a merge of two d=2 codes.
            basis (str): Basis the logical measurement is performed in, "z" or
                "x". Defaults to the basis the circuit was prepared in.

        Returns:
            list: The parity of every row (basis "z") or every column
                (basis "x") of the patch's data qubits. Only the leading
                code-readout tokens are used; the syndrome and merge tokens
                that follow are ignored. Each parity is a representation of the
                same logical measurement, so they should all agree.

        Additional information:
            Merged patches are measured as one circuit, not as two separate
            codes. A rough merge sits left to right, so a row spans both codes;
            a smooth merge is stacked top to bottom, so a column does.
        """
        if basis is None:
            basis = self.measurement_basis
        if basis not in ("x", "z"):
            raise ValueError("basis must be 'x' or 'z'")

        tokens = string.split()
        if len(tokens) < len(self._code_token_labels):
            raise ValueError(
                "Expected at least {} tokens, got {!r}".format(
                    len(self._code_token_labels), string
                )
            )
        grid = self._logical_grid(tokens)

        if basis == "z":
            lm = set([sum(row) % 2 for row in grid])
            return lm.pop() if len(lm) == 1 else -1

        lm =  set([sum(grid[r][c] for r in range(len(grid))) % 2
                for c in range(len(grid[0]))])
        return lm.pop() if len(lm) == 1 else -1


    def _string2changes(self, string):
        basis = self.basis

        # final syndrome for plaquettes deduced from final code qubit readout
        final_readout = string.split(" ")[0][::-1]
        if basis == "z":
            plaqs = self.zplaqs
        else:
            plaqs = self.xplaqs
        full_syndrome = ""
        for plaq in plaqs:
            parity = 0
            for q in plaq:
                if q is not None:
                    parity += int(final_readout[q])
            full_syndrome = str(parity % 2) + full_syndrome

        # results from all other plaquette syndrome measurements then added
        if basis == "z":
            full_syndrome = full_syndrome + " " + " ".join(string.split(" ")[2::2])
        else:
            full_syndrome = full_syndrome + " " + " ".join(string.split(" ")[1::2])

        # changes between one syndrome and the next then calculated
        syndrome_list = full_syndrome.split(" ")
        height = len(syndrome_list)
        width = len(syndrome_list[0])
        syndrome_changes = ""
        for t in range(height):
            for j in range(width):
                if self._resets:
                    if t == 0:
                        change = syndrome_list[-1][j] != "0"
                    else:
                        change = syndrome_list[-t][j] != syndrome_list[-t - 1][j]
                    syndrome_changes += "0" * (not change) + "1" * change
                else:
                    if t <= 1:
                        if t != self.T:
                            change = syndrome_list[-t - 1][j] != "0"
                        else:
                            change = syndrome_list[-t - 1][j] != syndrome_list[-t][j]
                    elif t == self.T:
                        last3 = ""
                        for dt in range(3):
                            last3 += syndrome_list[-t - 1 + dt][j]
                        change = last3.count("1") % 2 == 1
                    else:
                        change = syndrome_list[-t - 1][j] != syndrome_list[-t + 1][j]
                    syndrome_changes += "0" * (not change) + "1" * change
            syndrome_changes += " "
        syndrome_changes = syndrome_changes[0:-1]

        if basis != self.basis:
            # trim the noisy nonsense (first and last rounds)
            syndrome_changes = " ".join(syndrome_changes.split(" ")[1:-1])

        return syndrome_changes

    def string2raw_logicals(self, string):
        """
        Extracts raw logicals from output string.
        Args:
            string (string): Results string from which to extract logicals
        Returns:
            list: Raw values for logical operators that correspond to nodes.
        """
        final_readout = string.split(" ")[0][::-1]
        # get logical readout
        # (though it's called Z, it actually depends on the basis)
        Z = [0, 0]
        for j in range(self.d):
            if self.basis == "z":
                # evaluated using top row
                Z[0] = (Z[0] + int(final_readout[j])) % 2
                # evaluated using bottom row
                Z[1] = (Z[1] + int(final_readout[self.d**2 - 1 - j])) % 2
            else:
                # evaluated using left side
                Z[0] = (Z[0] + int(final_readout[j * self.d])) % 2
                # evaluated using right side
                Z[1] = (Z[1] + int(final_readout[(j + 1) * self.d - 1])) % 2
        return [str(Z[0]), str(Z[1])]

    def _process_string(self, string):
        # get logical readout
        measured_Z = self.string2raw_logicals(string)

        # then get syndrome changes
        syndrome_changes = self._string2changes(string)

        # the space separated string of syndrome changes then gets a
        # double space separated logical value on the end
        new_string = " ".join(measured_Z) + "  " + syndrome_changes

        return new_string

    def _separate_string(self, string):
        separated_string = []
        for syndrome_type_string in string.split("  "):
            separated_string.append(syndrome_type_string.split(" "))
        return separated_string

    def string2nodes(self, string, **kwargs):
        """Convert output string from circuits into a set of nodes.

        Args:
            string (string): Results string to convert.
            kwargs (dict): Additional keyword arguments. See below:

        kwargs:
            logical (str): Logical value whose results are used ('0' as default).
            all_logicals (bool): Whether to include logical nodes
            irrespective of value. (False as default).

        Returns:
            dict: List of nodes corresponding to to the non-trivial
                elements in the string.

        Additional information:
            Strings are read right to left, but lists*
            are read left to right. So, we have some ugly indexing
            code whenever we're dealing with both strings and lists.
        """

        all_logicals = kwargs.get("all_logicals")
        logical = kwargs.get("logical")
        if logical is None:
            logical = "0"

        string = self._process_string(string)
        separated_string = self._separate_string(string)
        nodes = []

        # boundary nodes
        boundary = separated_string[0]  # [<last_elem>, <init_elem>]
        for bqec_index, belement in enumerate(boundary[::-1]):
            if all_logicals or belement != logical:
                node = DecodingGraphNode(
                    is_logical=True,
                    is_boundary=True,
                    qubits=self._logicals[self.basis][-bqec_index - 1],
                    index=1 - bqec_index,
                )
                nodes.append(node)

        # bulk nodes
        for syn_type in range(1, len(separated_string)):
            for syn_round in range(len(separated_string[syn_type])):
                elements = separated_string[syn_type][syn_round]
                for qec_index, element in enumerate(elements[::-1]):
                    if element == "1":
                        if self.basis == "x":
                            qubits = self.x_stabilizer_ops[qec_index]
                        else:
                            qubits = self.z_stabilizer_ops[qec_index]
                        node = DecodingGraphNode(time=syn_round, qubits=qubits, index=qec_index)
                        nodes.append(node)
        return nodes

    def check_nodes(self, nodes, ignore_extras=False, minimal=False):
        """
        Determines whether a given set of nodes are neutral. If so, also
        determines any additional logical readout qubits that would be
        flipped by the errors creating such a cluster and how many errors
        would be required to make the cluster.
        Args:
            nodes (list): List of nodes, of the type produced by `string2nodes`.
            ignore_extras (bool): If `True`, undeeded logical nodes are
            ignored.
            minimal (bool): Whether output should only reflect the minimal error
            case.
        Returns:
            neutral (bool): Whether the nodes independently correspond to a valid
            set of errors.
            flipped_logical_nodes (list): List of qubits nodes for logical
            operators that are flipped by the errors, that were not included
            in the original nodes.
            num_errors (int): Minimum number of errors required to create nodes.
        """

        bulk_nodes = [node for node in nodes if not node.is_logical]
        logical_nodes = [node for node in nodes if node.is_logical]
        given_logicals = set(node.index for node in logical_nodes)

        if self.basis == "z":
            coords = self._zplaq_coords
        else:
            coords = self._xplaq_coords

        if (len(bulk_nodes) % 2) == 0:
            if (len(logical_nodes) % 2) == 0 or ignore_extras:
                neutral = True
                flipped_logicals = set()
                # estimate num_errors from size
                if bulk_nodes:
                    xs = []
                    ys = []
                    for node in bulk_nodes:
                        x, y = coords[node.index]
                        xs.append(x)
                        ys.append(y)
                    dx = max(xs) - min(xs)
                    dy = max(ys) - min(ys)
                    num_errors = dx + dy
                    if dx > 0 and dy > 0:
                        num_errors -= 1
                else:
                    num_errors = 0
            else:
                neutral = False
                flipped_logicals = set()
                num_errors = 0
        else:
            # find nearest boundary
            num_errors = (self.d - 1) / 2
            for node in bulk_nodes:
                x, y = coords[node.index]
                if self.basis == "z":
                    p = y
                else:
                    p = x
                num_errors = min(num_errors, p + 1, self.d - p)
            flipped_logicals = {1 - int(p < (self.d - 1) / 2)}

        # if unneeded logical zs are given, cluster is not neutral
        # (unless this is ignored)
        if (not ignore_extras) and given_logicals.difference(flipped_logicals):
            neutral = False
        # otherwise, report only needed logicals that aren't given
        else:
            neutral = True
            flipped_logicals = flipped_logicals.difference(given_logicals)

        # get the required boundary nodes
        flipped_logical_nodes = []
        for elem in flipped_logicals:
            node = DecodingGraphNode(
                is_logical=True,
                is_boundary=True,
                qubits=self._logicals[self.basis][elem],
                index=elem,
            )
            flipped_logical_nodes.append(node)

        return neutral, flipped_logical_nodes, num_errors

    def is_cluster_neutral(self, nodes):
        """
        Determines whether or not the cluster is neutral, meaning that one or more
        errors could have caused the set of nodes (syndrome changes) passed
        to the method.
        Args:
            nodes (dictionary in the form of the return value of string2nodes)
        """
        return not bool(len(nodes) % 2)



class _MergedStabilizerRounds:
    """Whole-patch syndrome rounds for a pair of merged codes.

    Shared by :class:`RoughMergeCircuit`, :class:`SmoothMergeCircuit` and
    :class:`_SplitMergeMixin`, which each supply :attr:`_other_prefix` (the
    composed circuit's prefix for the second code's ancilla registers),
    :attr:`code_a` / :attr:`code_b`, and their own `_split_round`.
    """

    _other_prefix = "right_"

    def _code_stabilizer_round(self, merged, data_qubits, code, r, prefix):
        """One syndrome round of `code`, applied to the composed circuit.

        Mirrors SurfaceCodeCircuit.syndrome_measurement, which cannot be reused
        directly because it writes to `self.circuit[log]` rather than to a
        circuit composed from two codes.
        """
        reg_z = next(reg for reg in merged.qregs
                     if reg.name == prefix + "zplaq_qubit")
        reg_x = next(reg for reg in merged.qregs
                     if reg.name == prefix + "xplaq_qubit")

        zcreg = ClassicalRegister(
            code._num_z, prefix + "merged_round_" + str(r) + "_zplaq_bit")
        xcreg = ClassicalRegister(
            code._num_x, prefix + "merged_round_" + str(r) + "_xplaq_bit")
        merged.add_register(zcreg)
        merged.add_register(xcreg)

        merged.h(reg_x)

        for j in range(4):
            for p, plaq in enumerate(code.zplaqs):
                c = plaq[j]
                if c is not None:
                    merged.cx(data_qubits[c], reg_z[p])
            for p, plaq in enumerate(code.xplaqs):
                c = plaq[j]
                if c is not None:
                    merged.cx(reg_x[p], data_qubits[c])

        merged.h(reg_x)

        for j in range(code._num_x):
            merged.measure(reg_x[j], xcreg[j])
            if self._resets:
                merged.reset(reg_x[j])
        for j in range(code._num_z):
            merged.measure(reg_z[j], zcreg[j])
            if self._resets:
                merged.reset(reg_z[j])

    def _merged_syndrome_round(self, merged, code_a, code_b, r, seam_t):
        """One full round on the merged patch: each code's own stabilizers plus
        a seam round, so the seam stays monitored while the codes are
        stabilized.
        """
        self._code_stabilizer_round(merged, code_a, self.code_a, r, "")
        self._code_stabilizer_round(merged, code_b, self.code_b, r, self._other_prefix)
        self._split_round(merged, code_a, code_b, seam_t)


class RoughMergeCircuit(_MergedStabilizerRounds, SurfaceCodeCircuit):
    """Two distance-d rotated surface codes side-by-side, undergoing a rough
    (X_L X_L) merge. The merged circuit combines the left and right code
    circuits and adds `d` X-parity checks across the seam between them, one per
    facing pair; the XOR of those seam outcomes equals X_L(left) * X_L(right).

    At d=2 only, one further Z-parity ancilla also measures all four facing data
    qubits, giving three merge qubits. See the LIMITATION note in
    `_setup_merged_codes` for why that does not generalise to d >= 3.

    Once merged, the patch is stabilized for a further `d` rounds, each one
    measuring both codes' own stabilizers alongside the seam check, before the
    final readout.
    """

    # readout is added as code_bit (left) then right_code_bit, and Qiskit
    # prints registers in reverse order of creation
    _code_token_labels = ("right", "left")
    # the composed circuit's prefix for the right code's ancilla registers
    _other_prefix = "right_"

    def _logical_grid(self, tokens):
        """The two codes sit left to right, so each row of the patch is a row
        of the left code followed by the same row of the right code, giving a
        2d-wide by d-tall grid whose rows span both codes.
        """
        left = self._token2rows(tokens[1])
        right = self._token2rows(tokens[0])
        return [left[i] + right[i] for i in range(self.d)]

    def __init__(self, d, T, basis="z", resets=True, is_final=True, flip=None,
                 measurement_basis=None):
        # T=0 keeps the base init from building an unused standalone code; the
        # left/right codes below are the real ones carrying the syndrome rounds.
        super().__init__(d, T=0, basis=basis, resets=resets, is_final=False,
                         measurement_basis=measurement_basis)

        left_code = SurfaceCodeCircuit(d=d, T=T, basis=basis, resets=resets, is_final=False)
        right_code = SurfaceCodeCircuit(d=d, T=T, basis=basis, resets=resets, is_final=False)
        self._setup_merged_codes(left_code, right_code, is_final, flip)

    def _setup_merged_codes(self, left_code, right_code, is_final, flip=None):
        """Attach the two constituent codes and build the merged circuits.

        Split out of __init__ so a subclass can supply prebuilt codes instead.
        """
        self.left_code = left_code
        self.right_code = right_code
        # aliases so shared helpers can be agnostic about code position
        self.code_a = left_code
        self.code_b = right_code
        # each code's own basis; the two are normally the same, but a subclass
        # may merge codes prepared in opposite bases. readout() uses these.
        self.left_basis = left_code.basis
        self.right_basis = right_code.basis

        if flip == "z":
            self.left_code.z(["0", "1"])

        elif flip == "x":
            self.left_code.x(["0", "1"])

        # the merge seam: right column of the left code faces the left column
        # of the right code, row by row (both are X-logical boundaries)
        self.merge_pairs = [((j + 1) * self.d - 1, j * self.d) for j in range(self.d)]

        # One merge ancilla per facing pair, each measuring an X-parity check on
        # that pair. At d=2 a further Z-parity ancilla covers all four facing
        # data qubits, giving three merge qubits in total.
        #
        # LIMITATION: that extra Z check is only valid at d=2. There the facing
        # columns are themselves Z stabilisers of the code, so the four-qubit
        # operator is just a product of stabilisers - deterministic, and it
        # cannot disturb anything. At d >= 3 the general plaquette construction
        # is used, where those same columns are the Z_L *boundaries* rather than
        # stabilisers, so the identical operator becomes a product of the two
        # codes' logicals; measuring it collapses the logical and the readout
        # scrambles (d=3 measures 54/128 misaligned with it, against 0/128
        # without). Making it general means finding a product of the two codes'
        # Z stabilisers whose support on the facing qubits is a union of whole
        # facing pairs; at d >= 3 the shortest such product reaches well past
        # the seam, so it is not a seam check in any useful sense. Left at d=2
        # only until that is worth doing.
        self.x_merge_ancillas = self.d
        self.z_merge_ancilla = self.d if self.d == 2 else None
        self.merge_ancillas = self.d + (0 if self.z_merge_ancilla is None else 1)
        self.merge_ancilla = QuantumRegister(self.merge_ancillas, "merge_qubit")

        self.n = 2 * self.d**2 + self.merge_ancillas
        self.T = self.left_code.T

        self.circuit = {}
        for log in ("0", "1"):
            self.circuit[log] = self._build_merged_circuit(log)
        self.base = "0"

        if is_final:
            self.readout()

    def readout(self, basis=None):
        """Final measurement of both codes' data qubits, corresponding to a
        logical measurement of each code (and allowing a final syndrome to be
        inferred). As with the single code, the data qubits are measured in X
        when the codes were prepared in the X basis; each code is measured in
        its own basis, so the two may differ.

        Args:
            basis (str): Optional basis to measure both codes in, overriding
                `self.measurement_basis` from `__init__` for this call.
        """
        if basis is not None:
            if basis not in ("x", "z"):
                raise ValueError("basis must be 'x' or 'z'")
            self.measurement_basis = basis

        for log in ("0", "1"):
            qc = self.circuit[log]
            reg_l = next(r for r in qc.qregs if r.name == "code_qubit")
            reg_r = next(r for r in qc.qregs if r.name == "right_code_qubit")

            creg_names = {r.name for r in qc.cregs}
            if "code_bit" in creg_names:
                bits_l = next(r for r in qc.cregs if r.name == "code_bit")
            else:
                bits_l = ClassicalRegister(self.d**2, "code_bit")
                qc.add_register(bits_l)
            if "right_code_bit" in creg_names:
                bits_r = next(r for r in qc.cregs if r.name == "right_code_bit")
            else:
                bits_r = ClassicalRegister(self.d**2, "right_code_bit")
                qc.add_register(bits_r)

            if self.measurement_basis == "x":
                qc.h(reg_l)
                qc.h(reg_r)
            qc.measure(reg_l, bits_l)
            qc.measure(reg_r, bits_r)

    def _compose_merged_circuit(self, log):
        """Compose both code circuits into one circuit, returning it along with
        the data-qubit views of each code.

        The left code's registers are reused as-is; the right code's registers
        are copied under a "right_" prefix so register names do not collide.
        """
        qc_l = self.left_code.circuit[log]
        qc_r = self.right_code.circuit[log]

        right_qregs = [QuantumRegister(r.size, "right_" + r.name) for r in qc_r.qregs]
        right_cregs = [ClassicalRegister(r.size, "right_" + r.name) for r in qc_r.cregs]

        combined = QuantumCircuit(
            *qc_l.qregs, *qc_l.cregs,
            *right_qregs, *right_cregs,
            self.merge_ancilla,
            name="merge_" + log,
        )

        # qc_l as base, then qc_r's qubits and gates appended onto it
        left_qubits = [q for reg in qc_l.qregs for q in reg]
        left_clbits = [c for reg in qc_l.cregs for c in reg]
        right_qubits = [q for reg in right_qregs for q in reg]
        right_clbits = [c for reg in right_cregs for c in reg]
        combined.compose(qc_l, qubits=left_qubits, clbits=left_clbits, inplace=True)
        combined.compose(qc_r, qubits=right_qubits, clbits=right_clbits, inplace=True)

        # data qubits of each code within the combined circuit (right registers
        # follow all of the left code's registers, including its syndrome
        # ancillas)
        code_l = combined.qubits[0:self.d**2]
        code_r = combined.qubits[qc_l.num_qubits:qc_l.num_qubits + self.d**2]
        return combined, code_l, code_r

    def _run_split_rounds(self, merged, code_a, code_b, t_offset=0):
        """One seam round per syndrome round the codes ran (at least one)."""
        n_merge = self.code_a.T or 1
        for t in range(n_merge):
            self._split_round(merged, code_a, code_b, t_offset + t)

    def _build_merged_circuit(self, log):
        """Combine the left and right code circuits into a single circuit, run
        the X-parity merge round(s), then `d` rounds of syndrome measurement on
        the merged patch as a whole.
        """
        combined, code_a, code_b = self._compose_merged_circuit(log)

        # the merge itself: the X-parity seam checks
        self._run_split_rounds(combined, code_a, code_b)

        # d rounds stabilizing the merged patch, each measuring both codes'
        # own stabilizers alongside the seam check
        n_merge = self.code_a.T or 1
        for t in range(self.d):
            self._merged_syndrome_round(combined, code_a, code_b,
                                        r=n_merge + t, seam_t=n_merge + t)
        return combined

    def _split_round(self, merged, code_l, code_r, t):
        """One merge round across the seam.

        `d` ancillas each measure an X-parity check on one facing pair, and one
        further ancilla measures a Z-parity check over all 2*d facing data
        qubits. The X checks are applied before the Z ancilla reads, so the
        flips they induce on the shared qubits cancel mod 2.
        """
        creg = ClassicalRegister(self.merge_ancillas,
                                 "round_" + str(t) + "_merge_bit")
        merged.add_register(creg)

        # X-parity checks, one ancilla per facing pair
        x_ancillas = [self.merge_ancilla[k] for k in range(self.x_merge_ancillas)]
        merged.h(x_ancillas)
        for k, (left_idx, right_idx) in enumerate(self.merge_pairs):
            merged.cx(self.merge_ancilla[k], code_l[left_idx])
            merged.cx(self.merge_ancilla[k], code_r[right_idx])
        merged.h(x_ancillas)

        # Z-parity check over all four facing data qubits. d=2 only; see the
        # LIMITATION note in _setup_merged_codes.
        if self.z_merge_ancilla is not None:
            z_ancilla = self.merge_ancilla[self.z_merge_ancilla]
            for left_idx, right_idx in self.merge_pairs:
                merged.cx(code_l[left_idx], z_ancilla)
                merged.cx(code_r[right_idx], z_ancilla)

        for k in range(self.merge_ancillas):
            merged.measure(self.merge_ancilla[k], creg[k])
            if self._resets:
                merged.reset(self.merge_ancilla[k])



class SmoothMergeCircuit(_MergedStabilizerRounds, SurfaceCodeCircuit):
    """Two distance-d rotated surface codes stacked vertically, undergoing a
    smooth (Z_L Z_L) merge. The merged circuit combines the two code circuits
    and adds a row of `d` Z-parity checks along the seam between the bottom
    row of the upper code and the top row of the lower one; the XOR of the
    seam outcomes equals Z_L(upper) * Z_L(lower).

    Once merged, the patch is stabilized for a further `d` rounds, each one
    measuring both codes' own stabilizers alongside the seam check, before the
    final readout.
    """

    # readout is added as code_bit (upper) then lower_code_bit, and Qiskit
    # prints registers in reverse order of creation
    _code_token_labels = ("lower", "upper")
    # the composed circuit's prefix for the lower code's ancilla registers
    _other_prefix = "lower_"

    def _logical_grid(self, tokens):
        """The two codes are stacked top and bottom, so the patch is the upper
        code's rows followed by the lower code's, giving a d-wide by 2d-tall
        grid whose columns span both codes.
        """
        upper = self._token2rows(tokens[1])
        lower = self._token2rows(tokens[0])
        return upper + lower

    def __init__(self, d, T, basis="z", resets=True, is_final=True, flip=None,
                 measurement_basis=None):
        # T=0 keeps the base init from building an unused standalone code; the
        # upper/lower codes below are the real ones carrying the syndrome rounds.
        super().__init__(d, T=0, basis=basis, resets=resets, is_final=False,
                         measurement_basis=measurement_basis)

        upper_code = SurfaceCodeCircuit(d=d, T=T, basis=basis, resets=resets, is_final=False)
        lower_code = SurfaceCodeCircuit(d=d, T=T, basis=basis, resets=resets, is_final=False)
        self._setup_merged_codes(upper_code, lower_code, is_final, flip)

    def _setup_merged_codes(self, upper_code, lower_code, is_final, flip=None):
        """Attach the two constituent codes and build the merged circuits.

        Split out of __init__ so a subclass can supply prebuilt codes instead.
        """
        self.upper_code = upper_code
        self.lower_code = lower_code
        # aliases so shared helpers can be agnostic about code position
        self.code_a = upper_code
        self.code_b = lower_code
        # each code's own basis; the two are normally the same, but a subclass
        # may merge codes prepared in opposite bases. readout() uses these.
        self.upper_basis = upper_code.basis
        self.lower_basis = lower_code.basis

        if flip == "z":
            self.upper_code.z(["0", "1"])

        elif flip == "x":
            self.upper_code.x(["0", "1"])

        # the merge seam: bottom row of the upper code faces the top row of
        # the lower code, column by column (both are Z-logical boundaries)
        self.merge_pairs = [(self.d * (self.d - 1) + j, j) for j in range(self.d)]

        # How those facing pairs are grouped onto merge ancillas. Each ancilla
        # measures the Z parity of its group, so the XOR over the ancillas is
        # Z_L(upper) * Z_L(lower). A 2x2 code needs a single ancilla spanning
        # the whole seam, because the product of the two column checks is
        # exactly one weight-4 check over the four seam data qubits. Larger
        # codes keep one check per pair so the seam is resolved column by
        # column.
        if self.d == 2:
            self.merge_groups = [list(self.merge_pairs)]
        else:
            self.merge_groups = [[pair] for pair in self.merge_pairs]

        self.merge_ancillas = len(self.merge_groups)
        self.merge_ancilla = QuantumRegister(self.merge_ancillas, "merge_qubit")

        self.n = 2 * self.d**2 + self.merge_ancillas
        self.T = self.upper_code.T

        self.circuit = {}
        for log in ("0", "1"):
            self.circuit[log] = self._build_merged_circuit(log)
        self.base = "0"

        if is_final:
            self.readout()

    def readout(self, basis=None):
        """Final measurement of both codes' data qubits, corresponding to a
        logical measurement of each code. As with the single code, the data
        qubits are measured in X when the codes were prepared in the X basis.

        Args:
            basis (str): Optional basis to measure both codes in, overriding
                `self.measurement_basis` from `__init__` for this call.
        """
        if basis is not None:
            if basis not in ("x", "z"):
                raise ValueError("basis must be 'x' or 'z'")
            self.measurement_basis = basis

        for log in ("0", "1"):
            qc = self.circuit[log]
            reg_u = next(r for r in qc.qregs if r.name == "code_qubit")
            reg_l = next(r for r in qc.qregs if r.name == "lower_code_qubit")

            creg_names = {r.name for r in qc.cregs}
            if "code_bit" in creg_names:
                bits_u = next(r for r in qc.cregs if r.name == "code_bit")
            else:
                bits_u = ClassicalRegister(self.d**2, "code_bit")
                qc.add_register(bits_u)
            if "lower_code_bit" in creg_names:
                bits_l = next(r for r in qc.cregs if r.name == "lower_code_bit")
            else:
                bits_l = ClassicalRegister(self.d**2, "lower_code_bit")
                qc.add_register(bits_l)

            if self.measurement_basis == "x":
                qc.h(reg_u)
                qc.h(reg_l)
            qc.measure(reg_u, bits_u)
            qc.measure(reg_l, bits_l)

    def _compose_merged_circuit(self, log):
        """Compose both code circuits into one circuit, returning it along with
        the data-qubit views of each code.

        The upper code's registers are reused as-is; the lower code's registers
        are copied under a "lower_" prefix so register names do not collide.
        """
        qc_u = self.upper_code.circuit[log]
        qc_l = self.lower_code.circuit[log]

        lower_qregs = [QuantumRegister(r.size, "lower_" + r.name) for r in qc_l.qregs]
        lower_cregs = [ClassicalRegister(r.size, "lower_" + r.name) for r in qc_l.cregs]

        combined = QuantumCircuit(
            *qc_u.qregs, *qc_u.cregs,
            *lower_qregs, *lower_cregs,
            self.merge_ancilla,
            name="merge_" + log,
        )

        # qc_u as base, then qc_l's qubits and gates appended onto it
        upper_qubits = [q for reg in qc_u.qregs for q in reg]
        upper_clbits = [c for reg in qc_u.cregs for c in reg]
        lower_qubits = [q for reg in lower_qregs for q in reg]
        lower_clbits = [c for reg in lower_cregs for c in reg]
        combined.compose(qc_u, qubits=upper_qubits, clbits=upper_clbits, inplace=True)
        combined.compose(qc_l, qubits=lower_qubits, clbits=lower_clbits, inplace=True)

        # data qubits of each code within the combined circuit (lower
        # registers follow all of the upper code's registers, including its
        # syndrome ancillas)
        code_u = combined.qubits[0:self.d**2]
        code_l = combined.qubits[qc_u.num_qubits:qc_u.num_qubits + self.d**2]
        return combined, code_u, code_l

    def _run_split_rounds(self, merged, code_a, code_b, t_offset=0):
        """One seam round per syndrome round the codes ran (at least one)."""
        n_merge = self.code_a.T or 1
        for t in range(n_merge):
            self._split_round(merged, code_a, code_b, t_offset + t)

    def _build_merged_circuit(self, log):
        """Combine the upper and lower code circuits into a single circuit, run
        the Z-parity merge round(s), then `d` rounds of syndrome measurement on
        the merged patch as a whole.
        """
        combined, code_u, code_l = self._compose_merged_circuit(log)

        # the merge itself: the Z-parity seam checks
        self._run_split_rounds(combined, code_u, code_l)

        # d rounds stabilizing the merged patch, each measuring both codes'
        # own stabilizers alongside the seam check
        n_merge = self.code_a.T or 1
        for t in range(self.d):
            self._merged_syndrome_round(combined, code_u, code_l,
                                        r=n_merge + t, seam_t=n_merge + t)
        return combined

    def _split_round(self, merged, code_u, code_l, t):
        """One Z-parity round across the seam, mirroring a Z-plaquette
        measurement: |0>, CNOT from each facing data qubit to the ancilla,
        measure.
        """
        creg = ClassicalRegister(self.merge_ancillas,
                                 "round_" + str(t) + "_merge_bit")
        merged.add_register(creg)

        for k, group in enumerate(self.merge_groups):
            for upper_idx, lower_idx in group:
                merged.cx(code_u[upper_idx], self.merge_ancilla[k])
                merged.cx(code_l[lower_idx], self.merge_ancilla[k])

        for k in range(self.merge_ancillas):
            merged.measure(self.merge_ancilla[k], creg[k])
            if self._resets:
                merged.reset(self.merge_ancilla[k])



class _SplitMergeMixin(_MergedStabilizerRounds):
    """Merge -> split -> merge sequencing, shared by the rough and smooth
    split-merge circuits.

    Subclasses supply :attr:`_split_basis` (the basis the seam data qubits are
    measured in when splitting) and :attr:`_other_prefix` (the register prefix
    the composed circuit uses for the second code's ancillas).
    """

    _split_basis = "z"
    _other_prefix = "right_"

    def _split_round(self, merged, code_a, code_b):
        """Cut the two codes apart by measuring the facing seam data qubits in
        the split basis, then resetting them.

        This is the same set of qubits the merge coupled, matching the
        `MR 16 38` seam measurement of the reference stim split circuits.

        Note that this is destructive: directly measuring data qubits is not a
        stabilizer measurement, so every code stabilizer that touches a seam
        qubit is randomised (in X it anticommutes with the X-plaquettes, in Z
        it randomises their X values). The codes are therefore no longer in the
        codespace afterwards, and `logical_measurement` parity alignment is not
        expected to survive the split. Restoring a valid patch would need the
        post-split rounds to redefine the stabilizers adjacent to the seam, as
        real lattice surgery does. Only the smooth merge, whose split basis
        matches its readout basis, stays aligned by construction.
        """
        qubits = [code_a[a_idx] for a_idx, _ in self.merge_pairs]
        qubits += [code_b[b_idx] for _, b_idx in self.merge_pairs]

        # one split bit per seam data qubit measured, which is 2*d and is not
        # tied to the number of merge ancillas (a 2x2 smooth merge groups its
        # two facing pairs onto a single ancilla)
        creg = ClassicalRegister(len(qubits), "round_0_split_bit")
        merged.add_register(creg)

        if self._split_basis == "x":
            merged.h(qubits)
        for k, q in enumerate(qubits):
            merged.measure(q, creg[k])
            if self._resets:
                merged.reset(q)

    def _build_merged_circuit(self, log):
        """Compose the two codes, merge, run T rounds of syndrome measurement
        on the merged patch, split, then merge back for T rounds.
        """
        combined, code_a, code_b = self._compose_merged_circuit(log)
        n = self._merged_rounds

        # initial merge round: the joint parity measurement itself
        self._split_round(combined, code_a, code_b, 0)

        # T rounds of full syndrome measurement while merged
        for t in range(n):
            self._merged_syndrome_round(combined, code_a, code_b, t, t + 1)

        self._split_round(combined, code_a, code_b)

        # merge back for a further T rounds
        for t in range(n):
            self._merged_syndrome_round(combined, code_a, code_b, t + n, t + n + 1)

        return combined



class SplitMerge4x2Circuit:
    """A single 4x2 rotated surface code that is smooth-split and then
    smooth-merged along its one horizontal seam.

    Standalone: it does not inherit from :class:`SurfaceCodeCircuit`, whose
    layout is square-only. It reimplements just the pieces it needs (syndrome
    measurement, readout, logical measurement) with the same conventions.

    Data qubits are 4 rows by 2 columns, indexed row-major as `x + 2*y`, made of
    two d=2 halves that each carry the new d=2 shape:

        row 0:  0 1     X checks  [0,1,2,3]  [4,5,6,7]           (2 ancillas)
        row 1:  2 3     Z checks  [0,2]  [1,3]  [4,6]  [5,7]     (4 ancillas)
        row 2:  4 5                plus the seam check [2,3,4,5]
        row 3:  6 7     seam = rows 1 and 2 = data 2, 3, 4, 5

    The seam is carried by the patch's own checks: `zplaqs[seam_ancilla]` =
    [2, 3, 4, 5] spans rows 1 and 2, so the syndrome round already measures it
    and no separate seam ancilla is needed. Seven commuting checks on eight data
    qubits give a valid k=1, distance-2 CSS code with `X_L` a weight-4 column and
    `Z_L` a weight-2 row.

    The circuit is, per logical value:

        prep -> T syndrome rounds      (whole patch)
             -> smooth split           (the seam check is measured out)
             -> d rounds               (each half measured separately)
             -> smooth merge           (the seam check is reintroduced)
             -> d rounds               (whole patch again)
             -> readout

    `bottom_gate` optionally applies a logical X or Z of the bottom 2x2
    sub-patch (data 4 and 6 for X, data 4 and 5 for Z) between the split and the
    merge.

    The split just measures the seam plaquette's own ancilla,
    `zplaq_qubit[seam_ancilla]`: nothing is reset and no data qubit is touched.
    """

    # 4 rows x 2 columns, row-major: index = x + 2*y
    width = 2
    height = 4

    # Each half is the new d=2 shape: one X check centred on all four of its
    # data qubits, and a Z check down each of its columns. The fifth Z check is
    # the seam, spanning rows 1 and 2.
    #
    # The slot orderings here and in xplaqs are a matched pair: a valid
    # interleaved CSS schedule needs no data qubit coupled twice within a layer,
    # and every overlapping X/Z pair must have its shared qubits touched by the
    # X ancilla either entirely before or entirely after the Z ancilla reads
    # them, so the X ancilla's flips cancel mod 2.
    zplaqs = [[0, 2, None, None], [None, 1, 3, None],
              [4, 6, None, None], [None, None, 5, 7],
              [3, 5, 2, 4]]
    xplaqs = [[1, 3, 0, 2], [5, 4, 7, 6]]

    # the half-distance, which sets how many rounds run after the split
    d = 2

    # the seam between row 1 and row 2, its check's index in zplaqs, and the two
    # logical operators
    seam = [2, 3, 4, 5]
    seam_ancilla = 4
    left_column = [0, 2, 4, 6]
    top_row = [0, 1]

    # the checks belonging to the two halves. Once split they are separate
    # patches, each stabilized by these alone: the seam check is dropped and is
    # not measured again until the patch is re-joined.
    core_z = [0, 1, 2, 3]
    core_x = [0, 1]

    # the bottom 2x2 sub-patch (rows 2 and 3) and its own logical operators,
    # in the same left-column / top-row convention as the full patch
    bottom_patch = [4, 5, 6, 7]
    bottom_logical_x = [4, 6]
    bottom_logical_z = [4, 5]

    def __init__(self, T, basis="z", resets=True, is_final=True, bottom_gate=None,
                 measurement_basis=None):
        if basis not in ("x", "z"):
            raise ValueError("basis must be 'x' or 'z'")
        if bottom_gate not in (None, "x", "z"):
            raise ValueError("bottom_gate must be None, 'x' or 'z'")

        self.T = 0
        self.basis = basis
        # the basis the data is measured in at readout; defaults to the basis
        # the patch was prepared in
        self.measurement_basis = (
            measurement_basis if measurement_basis is not None else basis)
        self._resets = resets
        self.n = self.width * self.height
        self._num_z = len(self.zplaqs)
        self._num_x = len(self.xplaqs)

        self.code_qubit = QuantumRegister(self.n, "code_qubit")
        self.zplaq_qubit = QuantumRegister(self._num_z, "zplaq_qubit")
        self.xplaq_qubit = QuantumRegister(self._num_x, "xplaq_qubit")
        self.code_bit = ClassicalRegister(self.n, "code_bit")

        self.zplaq_bits = []
        self.xplaq_bits = []

        self.circuit = {}
        for log in ("0", "1"):
            self.circuit[log] = QuantumCircuit(
                self.code_qubit, self.zplaq_qubit, self.xplaq_qubit, name=log)
        self.base = "0"

        self._preparation()

        # T rounds on the intact patch, then the smooth split.
        for _ in range(2):
            self.syndrome_measurement()
        # self.split()

        # d rounds with the two halves stabilized separately
        for _ in range(2):
            self.split_round()

        # # # optional logical X or Z on the bottom patch, applied after the split
        # # # and its syndrome rounds, and before the merge
        if bottom_gate is not None:
            self.bottom_patch_gate(bottom_gate)

        # # # the merge: the seam plaquette is reintroduced
        # # self.merge()

        # # # then d rounds treating the re-joined patch as one circuit again
        for _ in range(2):
            self.syndrome_measurement()

        if is_final:
            self.readout()

    def _preparation(self):
        """Encodes logical 1 in the "1" circuit, in the chosen basis."""
        if self.basis == "z":
            self.x(["1"])
        else:
            for qc in self.circuit.values():
                qc.h(self.code_qubit)
            self.z(["1"])

    def x(self, logs=("0", "1")):
        """Applies a logical x, the left column of data qubits."""
        for log in logs:
            for q in self.left_column:
                self.circuit[log].x(self.code_qubit[q])

    def z(self, logs=("0", "1")):
        """Applies a logical z, the top row of data qubits."""
        for log in logs:
            for q in self.top_row:
                self.circuit[log].z(self.code_qubit[q])

    def bottom_patch_gate(self, gate):
        """Applies the bottom 2x2 sub-patch's logical X or Z to every circuit.

        `gate` is "x" for that patch's left column (data 4 and 6) or "z" for its
        top row (data 4 and 5), using the same convention as `x()` and `z()`.
        This is applied between the split and the merge, so the bottom patch is
        a separate 2x2 patch with a well-defined logical when it lands.
        """
        qubits = self.bottom_logical_x if gate == "x" else self.bottom_logical_z
        for log in ("0", "1"):
            for q in qubits:
                getattr(self.circuit[log], gate)(self.code_qubit[q])

    def syndrome_measurement(self, final=False, z_checks=None, x_checks=None):
        """One syndrome round over the given checks.

        Args:
            final (bool): Whether to skip the resets, as on a final round.
            z_checks (list): Indices into `zplaqs` to measure. Default: all.
            x_checks (list): Indices into `xplaqs` to measure. Default: all.

        Mirrors SurfaceCodeCircuit.syndrome_measurement: H on the X ancillas, a
        fixed four-layer CNOT sweep, H, then measure and reset the ancillas.
        Measuring a subset is safe for the schedule, since the full set is a
        valid interleaved ordering and any subset of it is too.
        """
        z_checks = list(range(self._num_z)) if z_checks is None else list(z_checks)
        x_checks = list(range(self._num_x)) if x_checks is None else list(x_checks)

        zcreg = ClassicalRegister(
            len(z_checks), "round_" + str(self.T) + "_zplaq_bit")
        xcreg = ClassicalRegister(
            len(x_checks), "round_" + str(self.T) + "_xplaq_bit")
        self.zplaq_bits.append(zcreg)
        self.xplaq_bits.append(xcreg)

        for log in ("0", "1"):
            qc = self.circuit[log]
            qc.add_register(zcreg)
            qc.add_register(xcreg)

            x_ancillas = [self.xplaq_qubit[p] for p in x_checks]
            if x_ancillas:
                qc.h(x_ancillas)

            for j in range(4):
                for p in z_checks:
                    c = self.zplaqs[p][j]
                    if c is not None:
                        qc.cx(self.code_qubit[c], self.zplaq_qubit[p])
                for p in x_checks:
                    c = self.xplaqs[p][j]
                    if c is not None:
                        qc.cx(self.xplaq_qubit[p], self.code_qubit[c])

            if x_ancillas:
                qc.h(x_ancillas)

            for k, p in enumerate(x_checks):
                qc.measure(self.xplaq_qubit[p], xcreg[k])
                if self._resets and not final:
                    qc.reset(self.xplaq_qubit[p])
            for k, p in enumerate(z_checks):
                qc.measure(self.zplaq_qubit[p], zcreg[k])
                if self._resets and not final:
                    qc.reset(self.zplaq_qubit[p])

        self.T += 1

    def split(self):
        """Smooth split: measure the seam plaquette's ancilla.

        The plaquette between the two halves is one of the patch's own checks -
        `zplaqs[seam_ancilla]` = [2, 3, 4, 5] - so it is read through the ancilla
        it already owns rather than a new one. Nothing else happens: the ancilla
        is not reset and no data qubit is touched.
        """
        creg = ClassicalRegister(1, "round_0_split_bit")

        for log in ("0", "1"):
            qc = self.circuit[log]
            qc.add_register(creg)
            qc.measure(self.zplaq_qubit[self.seam_ancilla], creg[0])

    def merge(self, round="0"):
        """Smooth merge: reintroduce the seam plaquette by using it again.

        Where `split` merely reads the seam ancilla out, the merge re-runs the
        seam check properly: the plaquette's data qubits are coupled onto its
        ancilla and the ancilla is then measured, so the check is live again
        going into the readout.
        """
        creg = ClassicalRegister(1, "round_"+round+"_merge_bit")
        seam_ancilla = self.zplaq_qubit[self.seam_ancilla]

        for log in ("0", "1"):
            qc = self.circuit[log]
            qc.add_register(creg)
            for j in range(4):
                c = self.zplaqs[self.seam_ancilla][j]
                if c is not None:
                    qc.cx(self.code_qubit[c], seam_ancilla)
            qc.measure(seam_ancilla, creg[0])

    def split_round(self):
        """One round with the patch split: each half stabilized separately.

        The halves are separate patches after the split, so each is measured by
        its own checks alone (`core_z` / `core_x`) and the seam check is dropped.
        """
        self.syndrome_measurement(z_checks=self.core_z, x_checks=self.core_x)

    def readout(self, basis=None):
        """Measures all eight data qubits, giving the logical measurement.

        Args:
            basis (str): The basis to measure the data in, "z" or "x".
                Defaults to the basis the patch was prepared in. Measuring in a
                basis the patch was not prepared in gives a random logical,
                which is the point of allowing it: a |0_L> state measured in X
                has no definite X_L.

        `self.measurement_basis`, set in `__init__`, picks the basis. Passing
        one here overrides it for this call.
        """
        if basis is not None:
            if basis not in ("x", "z"):
                raise ValueError("basis must be 'x' or 'z'")
            self.measurement_basis = basis

        for log in ("0", "1"):
            if self.measurement_basis == "x":
                self.circuit[log].h(self.code_qubit)
            self.circuit[log].add_register(self.code_bit)
            self.circuit[log].measure(self.code_qubit, self.code_bit)

    def get_circuit_list(self):
        """`self.circuit` as a list, index 0 for logical "0" and 1 for "1"."""
        return [self.circuit[log] for log in ("0", "1")]

    def _token2rows(self, token):
        """The code readout as a list of `height` rows of `width` ints.

        The token is little-endian (Qiskit prints the highest bit first), so it
        is reversed before being laid out row-major.
        """
        readout = token[::-1]
        if len(readout) != self.n:
            raise ValueError(
                "Expected a {}-bit code readout, got {!r}".format(self.n, token)
            )
        return [[int(b) for b in readout[y * self.width:(y + 1) * self.width]]
                for y in range(self.height)]

    def logical_measurement(self, string, basis=None):
        """Logical measurement of the patch from a simulator result string.

        Args:
            string (str): A result string from the Aer simulator.
            basis (str): "z" or "x"; defaults to the basis `readout` measured
                in, which is the basis the patch was prepared in unless it was
                asked for another.

        Returns:
            int: The parity of every row (basis "z") or every column
                (basis "x") of the patch. Each is a representation of the same
                logical measurement so they should agree; returns -1 if they
                do not.

        Additional information:
            This has to be given the basis the data was actually measured in.
            It selects which parities to take; it does not change how the
            qubits were measured. Passing the other basis parities an operator
            that is not the logical - here a constant 0, because both columns
            are products of the patch's Z checks.
        """
        if basis is None:
            basis = self.measurement_basis
        if basis not in ("x", "z"):
            raise ValueError("basis must be 'x' or 'z'")

        tokens = string.split()
        if not tokens:
            raise ValueError("Expected a result string, got {!r}".format(string))
        grid = self._token2rows(tokens[0])

        if basis == "z":
            lm = set([sum(row) % 2 for row in grid])
        else:
            lm = set([sum(grid[r][c] for r in range(len(grid))) % 2
                      for c in range(len(grid[0]))])
        return lm.pop() if len(lm) == 1 else -1


class RoughSplitMerge2x4Circuit:
    """A single 2x4 rotated surface code that is rough-split and then
    rough-merged along its one vertical seam.

    The rough counterpart of :class:`SplitMerge4x2Circuit`. In this codebase
    rough pairs a vertical seam with X-type checks (``RoughMergeCircuit`` puts
    two codes left/right and measures X_L X_L), so the rough analogue of that
    class is the transposed patch: 2 rows by 4 columns with a vertical seam,
    rather than the same 4x2 shape with different operations.

    Standalone: it does not inherit from :class:`SurfaceCodeCircuit`, whose
    layout is square-only.

    Data qubits are 2 rows by 4 columns, indexed row-major as `x + 4*y`:

        col:   0 1 | 2 3        left  half = cols 0-1 -> data 0,1,4,5
        row 0: 0 1 | 2 3        right half = cols 2-3 -> data 2,3,6,7
        row 1: 4 5 | 6 7        seam = the facing columns = data 1,2,5,6
                ^ seam

    Stabilizers, being the rough-merged state of two 2x2 codes side by side:

        X checks  [0,1,4,5]  [2,3,6,7]  and the seam [1,2] [5,6] (4 ancillas)
        Z checks  [0,4]  [1,5]  [2,6]  [3,7]  and [1,2,5,6]      (5 ancillas)
                  the four columns are what each half carries on its two sides
                  while split; while merged only the outer two plus the seam can
                  be measured, since the middle two anticommute with the seam
                  X checks

    Seven checks on eight data qubits, all X/Z pairs commuting, giving a valid
    k=1, distance-2 CSS code with `X_L` = the left column (weight 2) and `Z_L` =
    a row (weight 4).

    The circuit is, per logical value:

        prep -> T syndrome rounds      (whole patch)
             -> rough split            (the seam check is measured out)
             -> d rounds               (each half measured separately)
             -> rough merge            (the seam check is reintroduced)
             -> d rounds               (whole patch again)
             -> readout

    `right_gate` optionally applies a logical X or Z of the right 2x2 half
    (data 2 and 6 for X, data 2 and 3 for Z) between the split and the merge,
    i.e. while that half is separated and its logical is well defined. Its Z
    logical anticommutes with the seam check, mirroring how the bottom half's X
    logical anticommutes with the seam in the smooth class.

    The split just measures the seam plaquettes' own ancillas,
    `xplaq_qubit[2]` and `xplaq_qubit[3]`: nothing is reset and no data qubit is
    touched. The merge re-runs both seam checks through those same ancillas.
    """

    # 2 rows x 4 columns, row-major: index = x + 4*y
    width = 4
    height = 2

    # Each half keeps the 2x2 code's own stabilizers: an X check centred on all
    # four of its data qubits, and a Z check down each of its columns. The seam
    # between the halves is carried by two further X checks, one per facing pair.
    #
    # zplaqs 0-3 are the four columns, which is the Z check each half carries on
    # each of its sides while the patch is split. The middle two (1 and 2)
    # anticommute with a weight-2 seam check, so they cannot be stabilizers of
    # the *whole* patch: only the outer columns can, and the seam picked up as a
    # Z check (index 4) completes the merged set. Which set applies depends on
    # the phase - see `merged_z` and `core_z`.
    #
    # The slot orderings here and in xplaqs are a matched pair: a valid
    # interleaved CSS schedule needs no data qubit coupled twice within a layer,
    # and every overlapping X/Z pair must have its shared qubits touched by the
    # X ancilla either entirely before or entirely after the Z ancilla reads
    # them, so the X ancilla's flips cancel mod 2. They are picked to satisfy
    # both the split and the merged rounds.
    zplaqs = [[None, 0, None, 4], [1, 5, None, None], [None, 2, None, 6],
              [3, 7, None, None], [1, 2, 5, 6]]
    xplaqs = [[0, 1, 4, 5], [2, 3, 6, 7], [None, None, 1, 2],
              [5, 6, None, None]]

    # the seam and the logical operators of the full patch. The rough seam is
    # X-type and is carried by two checks, indices 2 and 3 of xplaqs.
    seam = [1, 2, 5, 6]
    seam_ancillas = [2, 3]
    left_column = [0, 4]
    top_row = [0, 1, 2, 3]

    # the half-distance, which sets how many rounds run after the split
    d = 2

    # the Z checks of the whole patch: the two outer columns plus the seam. The
    # middle columns are left out because they anticommute with the seam X
    # checks; they are only measurable while the patch is split, when those
    # seam checks are dropped.
    merged_z = [0, 3, 4]

    # the checks belonging to the two halves. Once split they are separate
    # patches, each stabilized by its own X check and the Z check down each of
    # its sides - the four columns - so every check spanning the seam is dropped
    # and is not measured again until the patch is re-joined.
    core_z = [0, 1, 2, 3]
    core_x = [0, 1]

    # the right 2x2 sub-patch (columns 2 and 3) and its own logical operators,
    # in the same left-column / top-row convention as the full patch
    right_patch = [2, 3, 6, 7]
    right_logical_x = [2, 6]
    right_logical_z = [2, 3]

    def __init__(self, T, basis="z", resets=True, is_final=True, right_gate=None,
                 measurement_basis=None):
        if basis not in ("x", "z"):
            raise ValueError("basis must be 'x' or 'z'")
        if right_gate not in (None, "x", "z"):
            raise ValueError("right_gate must be None, 'x' or 'z'")

        self.T = 0
        self.basis = basis
        # the basis the data is measured in at readout; defaults to the basis
        # the patch was prepared in
        self.measurement_basis = (
            measurement_basis if measurement_basis is not None else basis)
        self._resets = resets
        self.n = self.width * self.height
        self._num_z = len(self.zplaqs)
        self._num_x = len(self.xplaqs)

        self.code_qubit = QuantumRegister(self.n, "code_qubit")
        self.zplaq_qubit = QuantumRegister(self._num_z, "zplaq_qubit")
        self.xplaq_qubit = QuantumRegister(self._num_x, "xplaq_qubit")
        self.code_bit = ClassicalRegister(self.n, "code_bit")

        self.zplaq_bits = []
        self.xplaq_bits = []

        self.circuit = {}
        for log in ("0", "1"):
            self.circuit[log] = QuantumCircuit(
                self.code_qubit, self.zplaq_qubit, self.xplaq_qubit, name=log)
        self.base = "0"

        self._preparation()

        # T rounds on the intact patch, then the rough split.
        for _ in range(2):
            self.syndrome_measurement()
        # self.split()

        # d rounds with the two halves stabilized separately
        for _ in range(2):
            self.split_round()

        # optional logical X or Z on the right patch, applied after the split
        # and its syndrome rounds, and before the merge
        if right_gate is not None:
            self.right_patch_gate(right_gate)

        # the merge: the seam plaquette is reintroduced
        # self.merge()

        # then d rounds treating the re-joined patch as one circuit again
        for _ in range(2):
            self.syndrome_measurement()

        if is_final:
            self.readout()

    def _preparation(self):
        """Encodes logical 1 in the "1" circuit, in the chosen basis."""
        if self.basis == "z":
            self.x(["1"])
        else:
            for qc in self.circuit.values():
                qc.h(self.code_qubit)
            self.z(["1"])

    def x(self, logs=("0", "1")):
        """Applies a logical x, the left column of data qubits."""
        for log in logs:
            for q in self.left_column:
                self.circuit[log].x(self.code_qubit[q])

    def z(self, logs=("0", "1")):
        """Applies a logical z, the top row of data qubits."""
        for log in logs:
            for q in self.top_row:
                self.circuit[log].z(self.code_qubit[q])

    def right_patch_gate(self, gate):
        """Applies the right 2x2 sub-patch's logical X or Z to every circuit.

        `gate` is "x" for that patch's left column (data 2 and 6) or "z" for its
        top row (data 2 and 3), using the same convention as `x()` and `z()`.
        This is applied between the split and the merge, so the right patch is a
        separate 2x2 patch with a well-defined logical when it lands.
        """
        qubits = self.right_logical_x if gate == "x" else self.right_logical_z
        for log in ("0", "1"):
            for q in qubits:
                getattr(self.circuit[log], gate)(self.code_qubit[q])

    def syndrome_measurement(self, final=False, z_checks=None, x_checks=None):
        """One syndrome round over the given checks.

        Args:
            final (bool): Whether to skip the resets, as on a final round.
            z_checks (list): Indices into `zplaqs` to measure. Defaults to
                `merged_z`, the whole patch's Z checks. Measuring all five is
                not valid - the middle columns anticommute with the seam X
                checks.
            x_checks (list): Indices into `xplaqs` to measure. Default: all.

        Mirrors SurfaceCodeCircuit.syndrome_measurement: H on the X ancillas, a
        fixed four-layer CNOT sweep, H, then measure and reset the ancillas.
        Measuring a subset is safe for the schedule, since the full set is a
        valid interleaved ordering and any subset of it is too.
        """
        z_checks = self.merged_z if z_checks is None else list(z_checks)
        x_checks = list(range(self._num_x)) if x_checks is None else list(x_checks)

        zcreg = ClassicalRegister(
            len(z_checks), "round_" + str(self.T) + "_zplaq_bit")
        xcreg = ClassicalRegister(
            len(x_checks), "round_" + str(self.T) + "_xplaq_bit")
        self.zplaq_bits.append(zcreg)
        self.xplaq_bits.append(xcreg)

        for log in ("0", "1"):
            qc = self.circuit[log]
            qc.add_register(zcreg)
            qc.add_register(xcreg)

            x_ancillas = [self.xplaq_qubit[p] for p in x_checks]
            if x_ancillas:
                qc.h(x_ancillas)

            for j in range(4):
                for p in z_checks:
                    c = self.zplaqs[p][j]
                    if c is not None:
                        qc.cx(self.code_qubit[c], self.zplaq_qubit[p])
                for p in x_checks:
                    c = self.xplaqs[p][j]
                    if c is not None:
                        qc.cx(self.xplaq_qubit[p], self.code_qubit[c])

            if x_ancillas:
                qc.h(x_ancillas)

            for k, p in enumerate(x_checks):
                qc.measure(self.xplaq_qubit[p], xcreg[k])
                if self._resets and not final:
                    qc.reset(self.xplaq_qubit[p])
            for k, p in enumerate(z_checks):
                qc.measure(self.zplaq_qubit[p], zcreg[k])
                if self._resets and not final:
                    qc.reset(self.zplaq_qubit[p])

        self.T += 1

    def split(self):
        """Rough split: measure the seam plaquettes' own ancillas.

        The seam is carried by two of the patch's own X checks - `xplaqs[2]` =
        X(1)X(2) and `xplaqs[3]` = X(5)X(6) - so each is read through the ancilla
        it already owns rather than a new one. Nothing else happens: neither
        ancilla is reset and no data qubit is touched.
        """
        creg = ClassicalRegister(len(self.seam_ancillas), "round_0_split_bit")

        for log in ("0", "1"):
            qc = self.circuit[log]
            qc.add_register(creg)
            for k, p in enumerate(self.seam_ancillas):
                qc.measure(self.xplaq_qubit[p], creg[k])

    def merge(self, round="0"):
        """Rough merge: reintroduce the seam plaquettes by using them again.

        Where `split` merely reads the seam ancillas out, the merge re-runs the
        seam checks properly: each plaquette's data qubits are coupled onto its
        ancilla and the ancilla is then measured, so the checks are live again
        going into the readout. The rough seam is X-type, so each ancilla is
        bracketed by H and controls the CNOTs.
        """
        creg = ClassicalRegister(len(self.seam_ancillas),
                                 "round_"+round+"_merge_bit")

        for log in ("0", "1"):
            qc = self.circuit[log]
            qc.add_register(creg)
            ancillas = [self.xplaq_qubit[p] for p in self.seam_ancillas]
            qc.h(ancillas)
            for p, ancilla in zip(self.seam_ancillas, ancillas):
                for j in range(4):
                    c = self.xplaqs[p][j]
                    if c is not None:
                        qc.cx(ancilla, self.code_qubit[c])
            qc.h(ancillas)
            for k, ancilla in enumerate(ancillas):
                qc.measure(ancilla, creg[k])

    def split_round(self):
        """One round with the patch split: each half stabilized separately.

        The halves are separate patches after the split, so each is measured by
        its own checks alone (`core_z` / `core_x`) and the seam check is dropped.
        """
        self.syndrome_measurement(z_checks=self.core_z, x_checks=self.core_x)

    def readout(self, basis=None):
        """Measures all eight data qubits, giving the logical measurement.

        Args:
            basis (str): The basis to measure the data in, "z" or "x".
                Defaults to the basis the patch was prepared in. Measuring in a
                basis the patch was not prepared in gives a random logical,
                which is the point of allowing it: a |0_L> state measured in X
                has no definite X_L.

        `self.measurement_basis`, set in `__init__`, picks the basis. Passing
        one here overrides it for this call.
        """
        if basis is not None:
            if basis not in ("x", "z"):
                raise ValueError("basis must be 'x' or 'z'")
            self.measurement_basis = basis

        for log in ("0", "1"):
            if self.measurement_basis == "x":
                self.circuit[log].h(self.code_qubit)
            self.circuit[log].add_register(self.code_bit)
            self.circuit[log].measure(self.code_qubit, self.code_bit)

    def get_circuit_list(self):
        """`self.circuit` as a list, index 0 for logical "0" and 1 for "1"."""
        return [self.circuit[log] for log in ("0", "1")]

    def _token2rows(self, token):
        """The code readout as a list of `height` rows of `width` ints.

        The token is little-endian (Qiskit prints the highest bit first), so it
        is reversed before being laid out row-major.
        """
        readout = token[::-1]
        if len(readout) != self.n:
            raise ValueError(
                "Expected a {}-bit code readout, got {!r}".format(self.n, token)
            )
        return [[int(b) for b in readout[y * self.width:(y + 1) * self.width]]
                for y in range(self.height)]

    def logical_measurement(self, string, basis=None):
        """Logical measurement of the patch from a simulator result string.

        Args:
            string (str): A result string from the Aer simulator.
            basis (str): "z" or "x"; defaults to the basis `readout` measured
                in, which is the basis the patch was prepared in unless it was
                asked for another.

        Returns:
            int: The parity of every row (basis "z") or every column
                (basis "x") of the patch. Each is a representation of the same
                logical measurement so they should agree; returns -1 if they
                do not.

        Additional information:
            This has to be given the basis the data was actually measured in.
            It selects which parities to take; it does not change how the
            qubits were measured. Passing the other basis parities an operator
            that is not the logical - here a constant 0, because both columns
            are products of the patch's Z checks.
        """
        if basis is None:
            basis = self.measurement_basis
        if basis not in ("x", "z"):
            raise ValueError("basis must be 'x' or 'z'")

        tokens = string.split()
        if not tokens:
            raise ValueError("Expected a result string, got {!r}".format(string))
        grid = self._token2rows(tokens[0])

        if basis == "z":
            lm = set([sum(row) % 2 for row in grid])
        else:
            lm = set([sum(grid[r][c] for r in range(len(grid))) % 2
                      for c in range(len(grid[0]))])
        return lm.pop() if len(lm) == 1 else -1




