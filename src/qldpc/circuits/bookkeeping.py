# SPDX-License-Identifier: Apache-2.0

"""Records of the qubits, measurements, and detectors of circuits."""

from __future__ import annotations

import collections
import copy
import dataclasses
from collections.abc import Hashable, ItemsView, Iterable, Iterator, Mapping, Sequence
from typing import Self

import numpy as np
import stim

from qldpc import codes


@dataclasses.dataclass
class QubitIDs:
    """Container to keep track of the indices and roles of qubits in a circuit."""

    data: tuple[int, ...]  # data qubits in an error-correcting code
    check: tuple[int, ...]  # qubits used to measure parity checks in an error-correcting code
    ancilla: tuple[int, ...]  # miscellaneous ancilla qubits
    reference: tuple[int, ...]  # ideal reference qubits used for channel characterization

    # identify X-check and Z-check qubits for CSS codes
    checks_x: tuple[int, ...] = ()
    checks_z: tuple[int, ...] = ()

    def __init__(
        self,
        data: int | Sequence[int],
        check: int | Sequence[int] = (),
        ancilla: int | Sequence[int] = (),
        *,
        reference: int | Sequence[int] = (),
    ) -> None:
        self.data = tuple(data if isinstance(data, Sequence) else range(data))
        check_start = max(self.data, default=-1) + 1
        self.check = tuple(
            check if isinstance(check, Sequence) else range(check_start, check_start + check)
        )
        ancilla_start = max(self.check, default=check_start - 1) + 1
        self.ancilla = tuple(
            ancilla
            if isinstance(ancilla, Sequence)
            else range(ancilla_start, ancilla_start + ancilla)
        )
        reference_start = max(self.ancilla, default=ancilla_start - 1) + 1
        self.reference = tuple(
            reference
            if isinstance(reference, Sequence)
            else range(reference_start, reference_start + reference)
        )
        all_qubits = self.data + self.check + self.ancilla + self.reference
        if len(all_qubits) != len(set(all_qubits)):
            raise ValueError("Qubit IDs must be distinct")

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        """Iterate over the tuples of data, check, and ancilla qubits, but not of reference qubits.

        This supports the three-value unpacking ``data, check, ancilla = qubit_ids``.
        """
        yield from (self.data, self.check, self.ancilla)

    @property
    def all_qubits(self) -> tuple[int, ...]:
        """Serialized tuple of all qubits tracked by this QubitIDs object."""
        return self.data + self.check + self.ancilla + self.reference

    @staticmethod
    def from_code(
        code: codes.QuditCode,
        *,
        num_ancillas: int = 0,
        num_references: int = 0,
        shift: int = 0,
    ) -> QubitIDs:
        """Initialize from an error-correcting code with specific parity checks.

        Data qubits are numbered from ``shift``, followed in turn by check, ancilla, and reference
        qubits.  For a :class:`~qldpc.codes.CSSCode`, the first ``code.num_checks_x`` check qubits
        form ``checks_x``, and the rest ``checks_z``; for any other code, both are empty.
        """
        data = tuple(range(len(code)))
        check = tuple(range(len(code), len(code) + code.num_checks))
        ancilla_start = max(check, default=len(code) - 1) + 1
        ancilla = tuple(range(ancilla_start, ancilla_start + num_ancillas))
        qubit_ids = QubitIDs(data, check, ancilla, reference=num_references)
        qubit_ids.checks_x = check[: code.num_checks_x] if isinstance(code, codes.CSSCode) else ()
        qubit_ids.checks_z = check[code.num_checks_x :] if isinstance(code, codes.CSSCode) else ()
        qubit_ids.shift(shift)
        return qubit_ids

    @staticmethod
    def validated(qubit_ids: QubitIDs, code: codes.QuditCode) -> QubitIDs:
        """Validate qubit IDs for the given code and return a copy."""
        if len(qubit_ids.data) != len(code) or len(qubit_ids.check) != code.num_checks:
            sites = "qubits" if code.field.order == 2 else "qudits"
            raise ValueError(
                f"The qubit IDs have {len(qubit_ids.data)} data qubits and {len(qubit_ids.check)}"
                f" check qubits, but the code has {len(code)} {sites} and {code.num_checks} checks."
                f"  Give one data qubit for each of its {sites} and one check qubit for each of its"
                " checks, as QubitIDs.from_code(code) does."
            )
        validated = QubitIDs(
            qubit_ids.data,
            qubit_ids.check,
            qubit_ids.ancilla,
            reference=qubit_ids.reference,
        )
        if isinstance(code, codes.CSSCode):
            validated.checks_x = tuple(validated.check[: code.num_checks_x])
            validated.checks_z = tuple(validated.check[code.num_checks_x :])
        return validated

    def max(self) -> int:
        """The largest index of any tracked qubit."""
        return max(self.all_qubits, default=-1)

    def shift(self, shift: int) -> QubitIDs:
        """Shift all qubit indices by the given amount and return self."""
        self.data = tuple(qq + shift for qq in self.data)
        self.check = tuple(qq + shift for qq in self.check)
        self.ancilla = tuple(qq + shift for qq in self.ancilla)
        self.reference = tuple(qq + shift for qq in self.reference)
        self.checks_x = tuple(qq + shift for qq in self.checks_x)
        self.checks_z = tuple(qq + shift for qq in self.checks_z)
        return self

    def shifted(self, shift: int) -> QubitIDs:
        """New QubitIDs object with shifted qubit indices."""
        qubit_ids = QubitIDs(
            self.data,
            self.check,
            self.ancilla,
            reference=self.reference,
        )
        qubit_ids.checks_x = self.checks_x
        qubit_ids.checks_z = self.checks_z
        return qubit_ids.shift(shift)

    def add_ancillas(self, number: int) -> None:
        """Add ancilla qubits."""
        if number > 0:
            start = self.max() + 1
            self.ancilla += tuple(range(start, start + number))

    def add_references(self, number: int) -> None:
        """Add ideal reference qubits."""
        if number > 0:
            start = self.max() + 1
            self.reference += tuple(range(start, start + number))


class Record(Mapping[Hashable, list[int]]):
    """An organized record of events in a Stim circuit.

    A record is essentially a dictionary that maps some key (such as a qubit index) to an ordered
    list of the events (such as measurements or detectors) associated with that key.  A record
    assumes that its n events are numbered 0, 1, ..., n - 1.

    Record is subclassed by MeasurementRecord to keep track of measurements in a circuit, and by
    DetectorRecord to keep track of the detectors in a circuit.
    """

    num_events: int
    key_to_events: dict[Hashable, list[int]]

    def __init__(
        self, initial_record: Mapping[Hashable, Iterable[int] | int] | None = None
    ) -> None:
        self.key_to_events = collections.defaultdict(list)
        if initial_record:
            _record = {  # convert initial_record into dict[Hashable, list[int]]
                key: list(events) if isinstance(events, Iterable) else [events]
                for key, events in initial_record.items()
            }
            self.key_to_events |= _record
        self.num_events = sum(len(events) for events in self.key_to_events.values())

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({dict(self.key_to_events)})"

    def __len__(self) -> int:
        """The number of keys associated with events in this record."""
        return len(self.key_to_events)

    def __iter__(self) -> Iterator[Hashable]:
        """Iterator over the keys associated with events in this record."""
        yield from self.key_to_events.keys()

    def __getitem__(self, key: Hashable) -> list[int]:
        """The events associated with a key."""
        if key not in self.key_to_events:
            raise KeyError(key)
        return list(self.key_to_events[key])

    def items(self) -> ItemsView[Hashable, list[int]]:
        """Iterator over keys and their associated events."""
        return self.key_to_events.items()

    def get_events(self, *keys: Hashable) -> list[int]:
        """All events associated with the given keys."""
        return [event for key in keys for event in self.key_to_events.get(key, [])]

    def copy(self) -> Self:
        """A copy of this Record."""
        return type(self)(
            {copy.deepcopy(key): copy.deepcopy(events) for key, events in self.items()}
        )

    def append(self, record: Mapping[Hashable, Iterable[int] | int], repeat: int = 1) -> None:
        """Append the given record to this one, ``repeat`` times.

        All event numbers in the appended record are increased by the number of events in the
        current record.  That is, if the current record holds n events numbered from 0 to ``n - 1``,
        then events (0, 1, ...) in the appended record are added to the current record as
        ``(n, n+1, ...)``.  Each repetition's events follow those of the previous one.

        Raises:
            ValueError: If repeat is negative.
        """
        if repeat < 0:
            raise ValueError("repeat must be non-negative")
        _record = {  # convert input record into dict[Hashable, list[int]]
            key: list(events) if isinstance(events, Iterable) else [events]
            for key, events in record.items()
        }
        num_events_in_record = sum(len(events) for _, events in _record.items())
        for key, events in _record.items():
            self.key_to_events[key].extend(
                [
                    self.num_events + measurement + repetition * num_events_in_record
                    for repetition in range(repeat)
                    for measurement in events
                ]
            )
        self.num_events += num_events_in_record * repeat

    def __iadd__(self, other: Mapping[Hashable, Iterable[int] | int]) -> Self:
        """Append the given record to this one.

        See help(qldpc.circuits.Record.append).
        """
        self.append(other)
        return self

    def __add__(self, other: Self) -> Self:
        """Combine two records."""
        record = self.copy()
        record.append(other)
        return record


class MeasurementRecord(Record):
    """An organized record of measurements in a Stim circuit."""

    def validate_num_measurements(self, num_measurements: int) -> None:
        """Validate synchronization with a circuit's measurement count.

        Args:
            num_measurements: The number of measurements in the circuit at the point where this
                record will be consumed.

        Raises:
            ValueError: If the circuit and record contain different numbers of measurements.
        """
        if num_measurements != self.num_events:
            raise ValueError(
                f"Measurement record contains {self.num_events} events, but the circuit contains "
                f"{num_measurements} measurements at this insertion point"
            )

    def get_target_rec(self, qubit: Hashable, measurement_index: int = -1) -> stim.GateTarget:
        """Retrieve a Stim measurement record target for the given qubit.

        Args:
            qubit: The qubit whose measurement record we want.
            measurement_index: An index specifying which measurement of the specified qubit we want.
                A measurement_index of 0 would be the first measurement of the qubit, while a
                measurement_index of -1 would be the most recent measurement.  Default value: -1.

        Returns:
            stim.target_rec: A Stim measurement record target.

        Raises:
            ValueError: If the qubit has no measurement at measurement_index.
        """
        measurements = self.get_events(qubit)
        if not -len(measurements) <= measurement_index < len(measurements):
            raise ValueError(
                f"Invalid measurement index {measurement_index} for qubit {qubit} with "
                f"{len(measurements)} measurements"
            )
        return stim.target_rec(measurements[measurement_index] - self.num_events)


class DetectorRecord(Record):
    """An organized record of detectors in a Stim circuit."""

    def get_detector(self, key: Hashable, detection_index: int = -1) -> int:
        """Retrieve a Stim detector (by index) associated with the given key.

        Args:
            key: The name associated with a sequence of detectors in the record.
            detection_index: An index specifying which detector in the specified sequence we want.
                A detection_index of 0 would be the first detector in the sequence, while a
                detection_index of -1 would be the last detector.  Default value: -1.

        Returns:
            int: The index of a detector.

        Raises:
            ValueError: If the key has no detector at detection_index.
        """
        detectors = self.get_events(key)
        if not -len(detectors) <= detection_index < len(detectors):
            raise ValueError(
                f"Invalid detection index {detection_index} for key '{key}' with {len(detectors)}"
                " detectors"
            )
        return detectors[detection_index]

    def after_post_selection(self, key: Hashable) -> DetectorRecord:
        """A record of the detectors remaining after post-selecting on the detectors of a key.

        If ``detector_record`` is the record of the detectors of a circuit, and ``dem_arrays`` is
        the :class:`~qldpc.decoders.DetectorErrorModelArrays` of its detector error model, then the
        record::

            new_detector_record = detector_record.after_post_selection(key)

        is the record of the detectors of::

            new_dem_arrays = dem_arrays.post_selected_on(detector_record.get_events(key))
        """
        # identify the indices of all detectors, and the detectors to remove
        last_detector = max(
            (max(detectors) for detectors in self.values() if detectors), default=-1
        )
        detector_indices = np.arange(last_detector + 1)
        detectors_to_remove = sorted(set(self.get_events(key)))

        # for each detector D, find how many of the detectors_to_remove are <= D
        index_shift = np.searchsorted(detectors_to_remove, detector_indices, side="left")

        # shift detector indices down and remove the post-selection key
        detector_indices -= index_shift
        return DetectorRecord(
            {
                other_key: detector_indices[detectors].tolist()
                for other_key, detectors in self.items()
                if other_key != key
            }
        )


def get_unaddressed_measurements(circuit: stim.Circuit) -> list[int]:
    """Identify measurements, by index, that are not addressed by detectors or observables.

    Raises:
        ValueError: If a detector or observable refers to a record that no earlier measurement
            produced.
    """
    num_measurements = 0
    addressed_measurements = set()
    for instruction in circuit.flattened():
        num_measurements += instruction.num_measurements
        if instruction.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            for target in instruction.targets_copy():
                if target.is_measurement_record_target:
                    # a record target rec[-k] has the value -k, and Stim accepts rec[-0]
                    measurement = num_measurements + target.value
                    if not 0 <= measurement < num_measurements:
                        raise ValueError(
                            f"{instruction} refers to a record that no earlier measurement produced"
                        )
                    addressed_measurements.add(measurement)
    return sorted(set(range(num_measurements)) - addressed_measurements)
