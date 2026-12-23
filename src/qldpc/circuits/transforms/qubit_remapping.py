# SPDX-License-Identifier: Apache-2.0

"""Relabeling the qubits of circuits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import stim

from ..common import StimCircuitLike

# the number of qubit indices that stim targets can address, since stim keeps them in 24 bits
_NUM_QUBIT_INDICES = 2**24

####################################################################################################
# qubit remapping


def with_remapped_qubits(
    circuit: StimCircuitLike,
    qubit_map: Mapping[int, int] | Sequence[int],
    *,
    inverse: bool = False,
) -> StimCircuitLike:
    """The same circuit, but with relabeled qubits.

    The map pairs distinct source qubits with distinct destinations.  Qubits outside both sets
    stay in place.  A circuit cannot use a destination that is not also a source, even if the
    corresponding source is unused.  For example, ``{0: 1}`` can move ``H 0`` to ``H 1``, but
    cannot leave ``H 1`` in place: the inverse would turn it into ``H 0``.

    For a ``stim.Circuit``, applying the map and then its inverse restores the original circuit.
    The rules apply to qubit targets in annotations and repeat blocks too, but not to padding
    bits of ``MPAD``.

    Args:
        circuit: The circuit to remap.
        qubit_map: Either a mapping (e.g., dictionary) from old to new qubit indices, or a sequence
            for which the qubit at index old_index gets mapped to new_index = qubit_map[old_index].
        inverse: If True, exchange sources and destinations before remapping.  Default: False.

    Returns:
        The input circuit with remapped qubits.

    Raises:
        ValueError: If the map has duplicate destinations, the circuit uses a destination that
            is not a source, or a remapped qubit index is out of range.
    """
    qubit_map = (
        qubit_map
        if isinstance(qubit_map, Mapping)
        else {old_index: new_index for old_index, new_index in enumerate(qubit_map)}
    )
    destinations = set(qubit_map.values())
    if len(destinations) != len(qubit_map):
        # Look up the conflicting sources only when the map is not injective.
        sources: dict[int, int] = {}
        for source, destination in qubit_map.items():
            if destination in sources:
                raise ValueError(
                    f"Qubits {sources[destination]} and {source} both map to qubit {destination}."
                    "  Give them distinct destinations."
                )
            sources[destination] = source
    if inverse:
        destinations = set(qubit_map)
        qubit_map = {val: key for key, val in qubit_map.items()}
    return _remap_circuit(circuit, qubit_map, destinations.difference(qubit_map))


def remap_qubit_target(target: stim.GateTarget, qubit_map: Mapping[int, int]) -> stim.GateTarget:
    """Remap the qubit addressed by a stim.GateTarget, if any.

    ``MPAD`` padding-bit targets are not qubits and are intentionally preserved by
    :func:`with_remapped_qubits` before this helper is called.

    Raises:
        ValueError: If the remapped qubit index is out of range.
    """
    if target.qubit_value is None:
        return target

    new_qubit_value = qubit_map.get(target.qubit_value, target.qubit_value)
    # Stim can interpret high bits of a raw target as flags such as measurement inversion.
    if not 0 <= new_qubit_value < _NUM_QUBIT_INDICES:
        raise ValueError(f"Qubit index {new_qubit_value} is out of range")
    if target.is_x_target or target.is_z_target or target.is_y_target:
        return stim.target_pauli(
            new_qubit_value,
            target.pauli_type,
            invert=target.is_inverted_result_target,
        )

    if target.is_inverted_result_target:
        return stim.target_inv(new_qubit_value)

    return stim.GateTarget(new_qubit_value)


def _remap_circuit(
    circuit: StimCircuitLike, qubit_map: Mapping[int, int], reserved: set[int]
) -> StimCircuitLike:
    """Relabel qubits with the same map and reserved destinations throughout nested blocks."""
    new_circuit = type(circuit)()
    previous_name = None
    for index in range(len(circuit)):
        op = circuit[index]
        if isinstance(op, stim.CircuitRepeatBlock):
            block = stim.CircuitRepeatBlock(
                repeat_count=op.repeat_count,
                body=_remap_circuit(op.body_copy(), qubit_map, reserved),
                tag=op.tag,
            )
            new_circuit.append(block)

        else:
            # MPAD targets encode padding bits, not qubit indices, despite stim exposing them as
            # qubit targets.  Relabeling them changes the sampled padding values.
            new_targets = (
                op.targets_copy()
                if op.name == "MPAD"
                else [
                    _remap_target_for_append(target, qubit_map, reserved)
                    for target in op.targets_copy()
                ]
            )
            # Slicing can leave consecutive instructions that Stim would fuse on append.
            # Removing a temporary separator with pop keeps their original boundary.
            if op.name == previous_name and isinstance(new_circuit, stim.Circuit):
                new_circuit.append("TICK")
                new_circuit.append(op.name, new_targets, op.gate_args_copy(), tag=op.tag)
                new_circuit.pop(-2)
            else:
                new_circuit.append(op.name, new_targets, op.gate_args_copy(), tag=op.tag)
        previous_name = op.name

    return new_circuit


def _remap_target_for_append(
    target: stim.GateTarget, qubit_map: Mapping[int, int], reserved: set[int]
) -> int | stim.GateTarget:
    """Reject reserved destinations, then remap a target, returning plain qubits as integers.

    Stim's GateTarget constructor is slow, and circuits accept integer qubits instead.  Other
    targets, and remapped values that are not valid qubit indices, go through
    :func:`remap_qubit_target`, so that they give the same targets and errors.
    """
    if target.qubit_value in reserved:
        source = next(q for q, dest in qubit_map.items() if dest == target.qubit_value)
        raise ValueError(
            f"Qubit {target.qubit_value} is used by the circuit but is also the destination of"
            f" qubit {source}.  Remap qubit {target.qubit_value} or choose a different destination"
            f" for qubit {source}."
        )
    if target.is_qubit_target and not target.is_inverted_result_target:
        qubit = qubit_map.get(target.value, target.value)
        if isinstance(qubit, int) and 0 <= qubit < _NUM_QUBIT_INDICES:
            return qubit
    return remap_qubit_target(target, qubit_map)
