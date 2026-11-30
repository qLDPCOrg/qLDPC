# SPDX-License-Identifier: Apache-2.0

"""Tools for identifying the transversal logical Clifford gates."""

from __future__ import annotations

import collections
from collections.abc import Collection, Sequence

import numpy as np
import numpy.typing as npt
import stim

from qldpc import abstract, cache, codes
from qldpc.math import op_to_string
from qldpc.objects import Pauli

from .common import _restrict_to_qubits
from .encoding import _get_logical_tableau_from_code_data, get_encoder_and_decoder

####################################################################################################
# transversal logical Clifford gates


@_restrict_to_qubits
def get_transversal_s(code: codes.CSSCode, *, validate: bool = True) -> stim.Circuit:
    """Get a physical circuit for a transversal logical ``S = diag(1, i)`` gate of the code.

    The returned circuit applies one physical S or S_DAG gate to each qubit, and thereby enacts a
    logical S gate on every logical qubit of the code.

    This construction only supports self-dual codes with equivalent logicals (SWEL):

    1. Self dual = CSS code with identical X and Z stabilizers.
    2. Equivalent logicals = applying a Hadamard to every physical qubit enacts a logical Hadamard
       on every logical qubit.  This property depends on the choice of logical operator basis.

    Args:
        code: The CSS code on which to apply the transversal gate.
        validate: If True (the default), reject codes that are not SWEL stabilizer codes.  If False,
            return the unchecked physical S/S_DAG circuit and leave correctness to the caller.
    """
    if validate:
        logs_z = code.get_logical_ops(Pauli.Z)
        if not np.array_equal(
            code.canonicalized.matrix_x, code.canonicalized.matrix_z
        ) or not np.array_equal(logs_z @ logs_z.T, np.eye(code.dimension, dtype=int)):
            raise ValueError(
                "Transversal S gate construction currently only supports SWEL stabilizer codes"
            )

    # Build a test circuit: physical S on all qubits
    test_circuit = stim.Circuit()
    test_circuit.append("S", range(len(code)))
    test_tableau = test_circuit.to_tableau()

    # Identify Pauli corrections in the "decoded" frame of logicals/stabilizers/destabilizers.
    encoder, decoder = get_encoder_and_decoder(code)
    decoded_tableau = encoder.then(test_tableau).then(decoder)
    *_, x_signs, z_signs = decoded_tableau.to_numpy()
    # A flip of an X-type operator is corrected by its Z-type dual, and vice versa.
    decoded_frame_correction = stim.PauliString.from_numpy(xs=z_signs, zs=x_signs)

    # Map the decoded-frame Pauli correction back to a physical Pauli.  For SWEL codes this
    # correction is purely Z-type (mod stabilizers), and appending a Z after an S makes it S_DAG, so
    # we can realize the correction by emitting S_DAG (rather than S) on the corrected qubits.
    physical_correction = decoded_frame_correction.after(encoder, targets=range(len(code)))
    _, physical_zs = physical_correction.to_numpy()

    circuit = stim.Circuit()
    circuit.append("S", np.flatnonzero(~physical_zs))
    circuit.append("S_DAG", np.flatnonzero(physical_zs))
    return circuit


@_restrict_to_qubits
def get_transversal_ops(
    code: codes.QuditCode,
    local_gates: Collection[str] = ("S", "H", "SWAP"),
    *,
    deform_code: bool = False,
    remove_redundancies: bool = True,
    with_magma: bool = False,
) -> list[tuple[stim.Tableau, stim.Circuit]]:
    """Logical tableaus and physical circuits induced by transversal automorphism generators.

    This method returns one logical/physical pair per generator of the transversal automorphism
    group.  It does not enumerate every Clifford in that group.  If ``remove_redundancies is True``,
    generator images that are logical Paulis or differ only by logical Pauli corrections are
    omitted; the result can therefore be empty even for a nontrivial automorphism group.

    Here local_gates must be a subset of {"S", "H", "SQRT_X", "SWAP"}.  The set describes the
    allowed local Pauli permutations; equivalent Stim ``C_XYZ``/``C_ZYX`` decompositions may appear
    in returned circuits when multiple local gates are allowed.

    If ``deform_code is True``, then a ``physical_circuit`` returned by this method has two effects,
    namely (a) transforming a logical state of the ``QuditCode`` by a corresponding logical Clifford
    gate, and (b) changing the code that encodes the logical state to
    ``code.deformed(physical_circuit, preserve_logicals=True)``.

    This function constructs a transversal automorphism group, which can take time exponential in
    the size of the code, run GAP, or prompt on standard input; see
    help(get_transversal_automorphism_group).

    Uses the methods of https://arxiv.org/abs/2409.18175.
    """
    group_aut = get_transversal_automorphism_group(
        code, local_gates, deform_code=deform_code, with_magma=with_magma
    )

    transversal_ops: list[tuple[stim.Tableau, stim.Circuit]] = []
    for generator in group_aut.generators:
        logical_tableau, physical_circuit = _get_transversal_automorphism_data(
            code, generator, local_gates, deform_code=deform_code
        )
        if not remove_redundancies or not (
            _is_pauli_tableau(logical_tableau)
            or any(
                _tableaus_are_equivalent_mod_paulis(logical_tableau, tableau)
                for tableau, _ in transversal_ops
            )
        ):
            transversal_ops.append((logical_tableau, physical_circuit))

    return transversal_ops


@_restrict_to_qubits
def get_transversal_automorphism_group(
    code: codes.QuditCode,
    local_gates: Collection[str] = ("S", "H", "SWAP"),
    *,
    deform_code: bool = False,
    with_magma: bool = False,
) -> abstract.Group:
    """Construct the transversal Clifford automorphism group of a QuditCode.

    In the literature on quantum codes, an automorphism of a code is a physical operation, built
    from single-qudit Clifford gates and a permutation of the qudits, that maps the stabilizer group
    (and the gauge group, for a subsystem code) onto itself, and thereby implements a logical
    Clifford operation.  A permutation automorphism uses no single-qudit gates (see
    :meth:`qldpc.codes.QuditCode.get_known_permutation_automorphism_group`).  With
    ``deform_code=False`` (the default), this function returns the transversal automorphism group of
    a QuditCode: the group of automorphisms whose single-qudit gates are generated by a given set of
    local gates, and that permute qudits only if "SWAP" is among the local gates.

    Here local_gates must be a subset of {"S", "H", "SQRT_X", "SWAP"}.

    Each member of the returned group is a permutation of ``s * len(code)`` points, where ``s`` is
    1, 2, or 3: the number of Pauli sectors, such as X and Z, that the group acts on.  Point
    ``k * len(code) + q`` stands for sector ``k`` of qudit ``q``, so each member records a
    permutation of the qudits together with an exchange of Pauli sectors on each qudit.
    :func:`get_transversal_ops` and :func:`get_transversal_circuits` turn members into logical
    tableaus and physical circuits.

    If ``deform_code is True``, then each member of the automorphism group constructed by this
    method corresponds to a ``physical_circuit`` that has two effects, namely (a) transforming a
    logical state of the ``QuditCode`` by a corresponding logical Clifford gate, and (b) changing
    the code that encodes the logical state to
    ``code.deformed(physical_circuit, preserve_logicals=True)``.

    Constructing this group computes the permutation automorphism group of a classical code, which
    can take time exponential in the size of the code, run GAP, or prompt on standard input; see
    help(qldpc.codes.ClassicalCode.get_permutation_automorphism_group).

    Uses the methods of https://arxiv.org/abs/2409.18175.
    """
    if not local_gates:
        return abstract.Group(abstract.GroupMember(range(len(code))))

    local_gates = _validate_local_gates(local_gates)
    allow_swaps = "SWAP" in local_gates
    local_gates.discard("SWAP")

    """
    Construct an instrumental classical code whose code words represent Pauli strings that satisfy
    some "effective" parity checks (i.e., commutation requirements).

    If computing the "ordinary" transversal automorphism group of a QuditCode (i.e., if deform_code
    is False), these effective parity checks are just the parity checks of the QuditCode, so the
    automorphism group of the instrumental classical code is the group of transversal physical
    operations that
    (a) preserve commutation with stabilizers (and gauge operators, if applicable), or equivalently
    (b) stabilize the logical Pauli group, thereby implementing logical Clifford operations.

    If deform_code is True, the effective parity checks are the logical Pauli operators of the
    QuditCode, so the automorphism group of the instrumental code represents the group of code
    deformations for which the logical Pauli group of the original QuditCode is a valid choice of
    logical Pauli group for the deformed QuditCode.
    """
    parity_checks = code.matrix if not deform_code else code.get_logical_ops()

    if not local_gates:
        # we are looking for transversal gates involving only two-qubit SWAPs
        matrix: npt.NDArray[np.int_] = parity_checks
        _code = codes.QuditCode(matrix).maybe_to_css()
        if isinstance(_code, codes.CSSCode):
            canonicalized_code = _code.canonicalized
            if np.array_equal(canonicalized_code.matrix_x, canonicalized_code.matrix_z):
                # Self-dual CSS: column permutations preserving H_x automatically preserve H_z
                matrix = canonicalized_code.matrix_x
            else:
                # For non-self-dual CSS, normalize the X- and Z-check automorphism groups
                # independently to the shared physical-qubit degree.  SWAPs act diagonally on both
                # sectors, so intersect the independently padded groups rather than assuming a
                # product factorization or self-commuting check rows.
                group_x = _group_acting_on_points(
                    canonicalized_code.code_x.get_permutation_automorphism_group(
                        with_magma=with_magma
                    ),
                    len(code),
                )
                group_z = _group_acting_on_points(
                    canonicalized_code.code_z.get_permutation_automorphism_group(
                        with_magma=with_magma
                    ),
                    len(code),
                )
                generators = _sympy_group_intersection_generators(group_x, group_z)
                return abstract.Group(*map(abstract.GroupMember, generators))

    else:
        # we are looking for transversal gates involving two-qubit SWAPs and single-qubit Cliffords
        matrix_x = parity_checks.reshape(-1, 2, len(code))[:, 0, :]
        matrix_z = parity_checks.reshape(-1, 2, len(code))[:, 1, :]
        if local_gates == {"H"}:
            # swapping sectors = swapping X <--> Z
            matrix = np.hstack([matrix_x, matrix_z])
        elif local_gates == {"S"}:
            # swapping sectors = swapping X <--> Y
            matrix = np.hstack([matrix_z, matrix_x + matrix_z])
        elif local_gates == {"SQRT_X"}:
            # swapping sectors = swapping Y <--> Z
            matrix = np.hstack([matrix_x, matrix_x + matrix_z])
        else:
            # we have a complete local Clifford gate set that can arbitrarily permute Pauli ops
            matrix = np.hstack([matrix_x, matrix_z, matrix_x + matrix_z])

    # compute the automorphism group of an instrumental classical code, as a group that acts on
    # every column of that code: a SymPy permutation group acts on only as many points as its
    # generators move, but the columns that no automorphism permutes still address qudits
    instrumental_code = codes.ClassicalCode(matrix)
    group_code = _group_acting_on_points(
        instrumental_code.get_permutation_automorphism_group(with_magma=with_magma),
        len(instrumental_code),
    )

    # identify the group of instrumental code transformations generated by the gate set
    num_sectors = len(instrumental_code) // len(code)
    column_perms = []
    if allow_swaps:
        # allow swapping qudits, which swaps corresponding columns in all "sectors" concurrently
        column_perms += [
            [(ss * len(code) + qq, ss * len(code) + qq + 1) for ss in range(num_sectors)]
            for qq in range(len(code) - 1)
        ]
    if local_gates:
        # local gates can permute "sectors" arbitrarily and independently on any qudit
        column_perms += [
            [(ss * len(code) + qq, (ss + 1) * len(code) + qq)]
            for ss in range(num_sectors - 1)
            for qq in range(len(code))
        ]
    group_gates = abstract.Group(*map(abstract.GroupMember, column_perms))

    # intersect the groups above to find the group generated by a transversal gate set
    group_aut_gens = _sympy_group_intersection_generators(group_code, group_gates)
    return abstract.Group(*map(abstract.GroupMember, group_aut_gens))


@_restrict_to_qubits
def get_transversal_circuits(
    code: codes.QuditCode,
    logical_circuits_or_tableaus: Sequence[stim.Circuit | stim.Tableau],
    local_gates: Collection[str] = ("S", "H", "SWAP"),
    *,
    deform_code: bool = False,
    with_magma: bool = False,
) -> list[stim.Circuit | None]:
    """Find transversal physical circuits (if any) that implement logical Clifford operations.

    Here local_gates must be a subset of {"S", "H", "SQRT_X", "SWAP"}.

    If ``deform_code is True``, then a ``physical_circuit`` returned by this method has two effects,
    namely (a) transforming a logical state of the ``QuditCode`` by a corresponding logical Clifford
    gate, and (b) changing the code that encodes the logical state to
    ``code.deformed(physical_circuit, preserve_logicals=True)``.

    This function constructs a transversal automorphism group, which may run GAP or prompt on
    standard input; see help(get_transversal_automorphism_group).

    .. warning::
        This method performs a brute-force search over the Clifford automorphisms of a code, and
        thereby generally has exponential runtime.
    """
    physical_circuits = [None] * len(logical_circuits_or_tableaus)

    # convert logical Cliffords into tableaus
    logical_tableaus: list[stim.Tableau] = []
    for logical_circuit_or_tableau in logical_circuits_or_tableaus:
        if isinstance(logical_circuit_or_tableau, stim.Tableau):
            tableau = logical_circuit_or_tableau
            if len(tableau) != code.dimension:
                raise ValueError(
                    f"Expected a logical tableau on {code.dimension} qubits, got {len(tableau)}"
                )
        else:
            if logical_circuit_or_tableau.num_qubits > code.dimension:
                raise ValueError(
                    f"Expected a logical circuit on at most {code.dimension} qubits, got "
                    f"{logical_circuit_or_tableau.num_qubits}"
                )
            if code.dimension:
                identity = stim.Circuit(f"I {code.dimension - 1}")
                tableau = (logical_circuit_or_tableau + identity).to_tableau()
            else:
                tableau = logical_circuit_or_tableau.to_tableau()
        logical_tableaus.append(tableau)

    # compute the group of transversal Cliffords
    group_aut = get_transversal_automorphism_group(
        code, local_gates, deform_code=deform_code, with_magma=with_magma
    )

    # perform a brute-force search for matching Clifford operations
    matching_ops: list[tuple[stim.Tableau, stim.Circuit] | None] = [None] * len(logical_tableaus)
    for automorphism in group_aut.generate():
        tableau, circuit = _get_transversal_automorphism_data(
            code, automorphism, local_gates, deform_code
        )
        for tt, logical_tableau in enumerate(logical_tableaus):
            if matching_ops[tt] is None and _tableaus_are_equivalent_mod_paulis(
                logical_tableau, tableau
            ):
                matching_ops[tt] = tableau, circuit
        if not any(op is None for op in matching_ops):
            break

    # add logical Pauli corrections to matching circuits
    for tt, (logical_tableau, matching_op) in enumerate(zip(logical_tableaus, matching_ops)):
        if matching_op is None:
            continue
        matching_tableau, matching_circuit = matching_op

        correction = code.field([0] * (2 * len(code)))
        *_, x_signs_l, z_signs_l = logical_tableau.to_numpy()
        *_, x_signs_m, z_signs_m = matching_tableau.to_numpy()
        for logical_qubit in range(code.dimension):
            if x_signs_l[logical_qubit] != x_signs_m[logical_qubit]:
                correction += code.get_logical_ops(Pauli.Z, symplectic=True)[logical_qubit]
            if z_signs_l[logical_qubit] != z_signs_m[logical_qubit]:
                correction += code.get_logical_ops(Pauli.X, symplectic=True)[logical_qubit]
        correction_circuit = _get_pauli_circuit(op_to_string(correction))

        physical_circuits[tt] = correction_circuit + matching_circuit

    return physical_circuits


def get_transversal_circuit(
    code: codes.QuditCode,
    logical_circuit_or_tableau: stim.Circuit | stim.Tableau,
    local_gates: Collection[str] = ("S", "H", "SWAP"),
    *,
    deform_code: bool = False,
    with_magma: bool = False,
) -> stim.Circuit | None:
    """Find a transversal physical circuit (if any) that implements a logical Clifford operation.

    Here local_gates must be a subset of {"S", "H", "SQRT_X", "SWAP"}.

    If ``deform_code is True``, then a ``physical_circuit`` returned by this method has two effects,
    namely (a) transforming a logical state of the ``QuditCode`` by a corresponding logical Clifford
    gate, and (b) changing the code that encodes the logical state to
    ``code.deformed(physical_circuit, preserve_logicals=True)``.

    This function constructs a transversal automorphism group, which may run GAP or prompt on
    standard input; see help(get_transversal_automorphism_group).

    .. warning::
        This method performs a brute-force search over the Clifford automorphisms of a code, and
        thereby generally has exponential runtime.
    """
    return get_transversal_circuits(
        code,
        [logical_circuit_or_tableau],
        local_gates,
        deform_code=deform_code,
        with_magma=with_magma,
    )[0]


def _is_pauli_tableau(tableau: stim.Tableau) -> bool:
    """Does this Tableau represent a Pauli operator?

    If so, it maps Pauli strings to themselves up to sign.
    """
    identity_mat = np.identity(len(tableau), dtype=bool)
    x2x, x2z, z2x, z2z, *_ = tableau.to_numpy()
    return (
        np.array_equal(identity_mat, x2x)
        and np.array_equal(identity_mat, z2z)
        and not np.any(x2z)
        and not np.any(z2x)
    )


def _tableaus_are_equivalent_mod_paulis(tableau_1: stim.Tableau, tableau_2: stim.Tableau) -> bool:
    """Are the two stabilizer tableaus equivalent, up to Paulis?"""
    x2x_1, x2z_1, z2x_1, z2z_1, *_ = tableau_1.to_numpy()
    x2x_2, x2z_2, z2x_2, z2z_2, *_ = tableau_2.to_numpy()
    return (
        np.array_equal(x2x_1, x2x_2)
        and np.array_equal(x2z_1, x2z_2)
        and np.array_equal(z2x_1, z2x_2)
        and np.array_equal(z2z_1, z2z_2)
    )


@cache.use_disk_cache(
    "group_intersection",
    key_func=lambda group_a, group_b: (
        group_a.hashable_generators(),
        group_b.hashable_generators(),
    ),
)
def _sympy_group_intersection_generators(
    group_a: abstract.Group, group_b: abstract.Group
) -> tuple[tuple[int, ...], ...]:
    """Get the generators of the intersection of two Sympy permutation groups.

    Both groups must act on the same number of points, since ``PermutationGroup.contains`` rejects
    permutations whose size differs from its group's degree.
    """
    degree = max(group_a.degree, group_b.degree)
    group_a = _group_acting_on_points(group_a, degree)
    group_b = _group_acting_on_points(group_b, degree)
    if group_a.order == 1 or group_b.order == 1:
        # the intersection is the identity, which subgroup_search cannot search for: a trivial group
        # has an empty base, so it cannot be sifted through
        return abstract.Group(abstract.GroupMember(range(degree))).hashable_generators()
    group_sympy = group_a.to_sympy().subgroup_search(group_b.to_sympy().contains)
    result = abstract.Group(group_sympy)
    if result.degree != degree:
        raise AssertionError(  # pragma: no cover - invariant of SymPy group normalization
            f"Expected intersection degree {degree}, got {result.degree}"
        )
    return result.hashable_generators()


def _group_acting_on_points(group: abstract.Group, degree: int) -> abstract.Group:
    """Reinterpret a group as acting on the given number of points, fixing the additional points."""
    generators = [abstract.GroupMember(member, size=degree) for member in group.generators]
    return abstract.Group(*generators)


@_restrict_to_qubits
def _get_transversal_automorphism_data(
    code: codes.QuditCode,
    automorphism: abstract.GroupMember,
    local_gates: Collection[str],
    deform_code: bool,
) -> tuple[stim.Tableau, stim.Circuit]:
    """Logical tableau and physical circuit for a transversal Clifford automorphism of a code.

    Here the local_gates and deform_code must be the same as those used to construct the
    automorphism group.
    """
    # construct a circuit with the desired action modulo destabilizers
    physical_circuit = stim.Circuit()
    physical_circuit += _get_pauli_permutation_circuit(code, automorphism, local_gates)
    physical_circuit += _get_swap_circuit(code, automorphism)

    # make sure that the physical circuit acts on all physical qubits
    if physical_circuit.num_qubits < len(code):
        physical_circuit.append("I", len(code) - 1)

    # Determine the effect of physical_circuit on "decoded" qubits, for which logicals, stabilizers,
    # and destabilizers are single-qubit Paulis.
    encoder, decoder = get_encoder_and_decoder(code, physical_circuit if deform_code else None)
    decoded_tableau = encoder.then(physical_circuit.to_tableau()).then(decoder)

    # Prepend Pauli corrections to the circuit: a product of destabilizers whose corresponding
    # stabilizers change sign under the physical_circuit.
    decoded_correction = "_" * code.dimension  # identity on the logical qubits
    for aa in range(code.dimension, len(code)):
        decoded_stabilizer_before = "_" * aa + "Z" + "_" * (len(code) - aa - 1)
        decoded_stabilizer_after = decoded_tableau(stim.PauliString(decoded_stabilizer_before))
        decoded_correction += "_" if decoded_stabilizer_after.sign == 1 else "X"
    correction = encoder(stim.PauliString(decoded_correction))
    physical_circuit = _get_pauli_circuit(correction) + physical_circuit

    # identify the logical tableau implemented by the physical circuit
    logical_tableau = _get_logical_tableau_from_code_data(
        code.dimension, code.gauge_dimension, encoder, decoder, physical_circuit
    )

    return logical_tableau, physical_circuit


def _validate_local_gates(local_gates: Collection[str]) -> set[str]:
    """Verify that the provided collection of local gates is supported."""
    allowed_gates = {"S", "H", "SQRT_X", "SWAP"}
    if isinstance(local_gates, str):
        raise TypeError("local_gates must be a collection of gate names, not a single string")
    if not allowed_gates.issuperset(local_gates):
        raise ValueError(
            f"Local Clifford gates (provided: {local_gates}) must be subset of {allowed_gates}"
        )
    return set(local_gates)


def _get_swap_circuit(code: codes.QuditCode, automorphism: abstract.GroupMember) -> stim.Circuit:
    """Construct the circuit of SWAPs applied by a transversal Clifford automorphism."""
    circuit = stim.Circuit()
    new_locs = [automorphism(qubit) % len(code) for qubit in range(len(code))]
    for cycle in abstract.GroupMember(new_locs).cyclic_form:
        loc_0 = cycle[0]
        for loc_1 in cycle[1:]:
            circuit.append("SWAP", [loc_0, loc_1])
    return circuit


@_restrict_to_qubits
def _get_pauli_permutation_circuit(
    code: codes.QuditCode,
    automorphism: abstract.GroupMember,
    local_gates: Collection[str],
) -> stim.Circuit:
    """Construct the circuit of local Pauli permutations applied by a transversal automorphism."""
    local_gates = _validate_local_gates(local_gates)
    local_gates.discard("SWAP")

    circuit = stim.Circuit()

    if len(local_gates) == 1:
        # there is only one local gate, and all it can do is permute two parity check sectors
        gate = next(iter(local_gates))  # extract the only gate
        for qubit in range(len(code)):
            if automorphism(qubit) >= len(code):
                circuit.append(gate, qubit)

    elif len(local_gates) > 1:
        # we have a complete local Clifford gate set that can permute Pauli sectors arbitrarily
        gate_targets = collections.defaultdict(list)
        for qubit in range(len(code)):
            pauli_perm = [automorphism(qubit + ss * len(code)) // len(code) for ss in range(3)]
            match pauli_perm:
                case [1, 0, 2]:  # X <--> Z
                    gate_targets["H"].append(qubit)
                case [0, 2, 1]:  # X <--> Y
                    gate_targets["S"].append(qubit)
                case [2, 1, 0]:  # Y <--> Z
                    gate_targets["H_YZ"].append(qubit)
                case [2, 0, 1]:  # ZXY <--> XYZ
                    gate_targets["C_ZYX"].append(qubit)
                case [1, 2, 0]:  # ZXY <--> ZYX
                    gate_targets["C_XYZ"].append(qubit)

        for gate, targets in gate_targets.items():
            circuit.append(gate, sorted(targets))

    return circuit


def _get_pauli_circuit(string: stim.PauliString) -> stim.Circuit:
    """Stim circuit to apply a Pauli string."""
    circuit = stim.Circuit()
    for pauli in ["X", "Y", "Z"]:
        if indices := string.pauli_indices(pauli):
            circuit.append(pauli, indices)
    return circuit
