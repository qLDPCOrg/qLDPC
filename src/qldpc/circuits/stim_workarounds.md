# Workarounds for slow paths and bugs of Stim

This guide lists the code in qLDPC that exists only because part of [Stim](https://github.com/quantumlib/Stim) is slow or has a bug, with one section for each, and says how to remove the code once Stim is fast or fixed.

Each site carries a marker that cites its section's label, the `sec-…` name of the anchor above the section's heading, so `git grep stim_workarounds.md#<label>` lists the section's sites.
A function that the migration deletes has the marker right after its docstring's summary line.
Anything else that the migration deletes or changes has the marker as a comment above it, apart from imports, calls of a name that the migration deletes, and passages of docstrings, which the steps name:

```python
# TEMPORARY until <trigger>: see circuits/stim_workarounds.md#<label>.
```

A trigger `stim>=X` holds once the `dependencies` of qLDPC's `pyproject.toml` require Stim `X` or later.
A trigger that Stim fixes an issue holds once they require a Stim release with the fix.
Any other trigger is a behavior of Stim that its section's script checks.
The cost of some of Stim's Python bindings varies widely between platforms ([quantumlib/Stim#1087](https://github.com/quantumlib/Stim/issues/1087)), so run a trigger's script on Linux, macOS, and Windows.
To migrate, time the call that the section's **Check** names, follow the section's steps, delete the imports that become unused, check that the call is no slower, and delete the section.
A section for a bug has no **Check**: follow its steps, delete the imports that become unused, and delete the section.

<a name="sec-tableau-resets"></a>
## Resets with random outcomes in stim.TableauSimulator

`stim.TableauSimulator` collapses a qubit by transposing its whole tableau, so a reset whose outcome is random takes time quadratic in the number of qubits, even if the qubit is unentangled.

**Trigger:** such resets take linear time, so that this script prints at most about 4 rather than about 16.

```python
import time
import stim

def reset_time(num_qubits: int) -> float:
    simulator = stim.TableauSimulator()
    simulator.set_num_qubits(num_qubits)
    resets = stim.Circuit("RX 0\nR 0")  # each reset has a random outcome
    start = time.perf_counter()
    for _ in range(10):
        simulator.do(resets)
    return time.perf_counter() - start

print(reset_time(4000) / reset_time(1000))
```

**Migration:**

1. In `encoding.get_state_stabilizers`, replace the marked `if`/`else` by `simulator.do(circuit)`.
2. Delete `_do_with_cheap_resets`, `_MIN_QUBITS_FOR_CHEAP_RESETS`, `_RESET_PAULIS`, `_PAULI_FLIPS`, and `_PAULI_SWAPS` of `encoding`, with their comments, and `test_state_stabilizers_with_cheap_resets` of `encoding_test`.

**Check:** `get_state_stabilizers(circuit, 2000)` for `circuit = stim.Circuit("\n".join(f"RX {q}\nCX {q} {q + 1}" for q in range(0, 2000, 2)))`.

<a name="sec-circuit-append"></a>
## stim.Circuit.append in stim 1.16

In stim 1.16, `stim.Circuit.append` converts each target slowly ([quantumlib/Stim#1087](https://github.com/quantumlib/Stim/issues/1087)), so the marked code builds circuits by parsing their text once.

**Trigger:** `stim>=1.17`.

**Migration:**

1. In `common.get_pauli_product_measurements`, `_post_selection.get_flag_detectors`, `encoding._get_fixed_parities_by_simulation`, and `fault_propagation._get_primitive_fault_signatures`, build each marked circuit with `stim.Circuit.append`, with `stim.target_combiner()` between the Pauli targets of each MPP product.
   Keep the checks of `get_pauli_product_measurements`, whose messages differ from Stim's.
2. Delete `common._get_pauli_product_text` and its call in `common_test`.
3. In `deferred_measurement`, make `_GateTarget.to_stim` return an uninverted qubit as an `int`, and replace `_CircuitInstruction.to_stim` by a method that appends the instruction to a given circuit, with `stim.target_combiner()` between the targets of each Pauli product.
4. Make `_get_circuit` append each instruction with that method.
   Delete its text path, its check for non-finite arguments, the import of `math`, and what its docstring and the comment block headed "instructions as Python objects" say about parsing text.
   Keep `_CircuitInstruction.__str__` and `_escape`, which error messages use, and that block's sentence on why the passes use these objects even in stim 1.17.
5. In `circuit_error_propagation._pack_unitary_part`, append each unitary instruction to the unitary circuit instead of collecting its text, and delete the marker and the comment about text.

**Check:** `certify_bounded_fault_propagation` on the circuit of `test_steane_preparation_meets_css_weight_but_not_physical_weight`, `get_circuit_error_propagation_table` on `stim.Circuit.generated("surface_code:rotated_memory_x", distance=9, rounds=9, after_clifford_depolarization=1e-3)`, and `to_deferred_measurement_form` on `stim.Circuit.generated("surface_code:rotated_memory_z", distance=9, rounds=9, after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3, after_reset_flip_probability=1e-3)`.

<a name="sec-dem-targets"></a>
## Targets of detector error models

Finding the targets of the errors of a detector error model through Stim's Python objects is slower than parsing the model's text, so `fault_propagation._get_error_targets` parses the text, for `_get_primitive_fault_signatures` and `_ErrorMechanismDescriber`.

**Trigger:** Stim's Python objects are at least as fast, so that this script, which computes the signature of each error both ways, prints at most 1 rather than about 3.
If Stim adds a way to read the targets of all errors at once, time that instead.

```python
import timeit
import stim

circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z", distance=9, rounds=9, after_clifford_depolarization=1e-3
)
dem = circuit.detector_error_model().flattened()
by_text = {f"D{jj}": 1 << jj for jj in range(dem.num_detectors)}
by_index = {jj: 1 << jj for jj in range(dem.num_detectors)}

def from_text() -> list[int]:
    signatures = []
    for line in str(dem).split("\n"):
        if line.startswith("error"):
            bits = 0
            for target in line[line.index(")") + 1 :].split():
                bits ^= by_text.get(target, 0)
            signatures.append(bits)
    return signatures

def from_objects() -> list[int]:
    signatures = []
    for instruction in dem:
        if instruction.type == "error":
            bits = 0
            for target in instruction.targets_copy():
                if target.is_relative_detector_id():
                    bits ^= by_index.get(target.val, 0)
            signatures.append(bits)
    return signatures

assert from_text() == from_objects()
print(timeit.timeit(from_objects, number=5) / timeit.timeit(from_text, number=5))
```

**Migration:**

1. In `fault_propagation._get_error_targets`, replace the parse of `str(dem)` by the loop of `from_objects` above, yielding each error instruction and its targets, and delete the comments about the text of targets.
2. In `_get_primitive_fault_signatures`, key `signature_bits` by detector index, look up only detector targets, as `from_objects` does, and reword the comment above it.
3. In `_ErrorMechanismDescriber`, store `str(instruction)` for each error instruction and `str(target)` for its targets, as the describer groups, compares, and reads them.
4. In `test_primitive_fault_signatures_follow_the_targets_of_error_mechanisms` of `fault_propagation_test`, delete the marked case, and make `get_signatures` return the sorted signatures without recomputing them from Stim's objects.

**Check:**

- `_get_primitive_fault_signatures(circuit, [], [], range(circuit.num_detectors))` for the circuit of the script.
- `certificate = certify_bounded_fault_propagation(prep, max_weight=1, max_counterexamples=None)` for `prep = DepolarizingNoiseModel(1e-3).noisy_circuit(get_encoding_circuit(SurfaceCode(9)))`, which has about 1,500 counterexamples: `str(certificate)`, and `get_equivalent_error_mechanisms`, `get_circuit_errors`, and `get_fired_detectors` on the error mechanisms of every counterexample.

<a name="sec-instruction-constructor"></a>
## The stim.CircuitInstruction constructor

Constructing a `stim.CircuitInstruction` is much slower than appending the instruction to an empty circuit and indexing it, so `common._new_instruction` does the latter.

**Trigger:** with stim 1.17 or later, the constructor is at least as fast as appending and indexing, so that this script, whose targets are like those that the callers of `_new_instruction` pass, prints at most 1 rather than about 32.

```python
import timeit
import stim

circuit = stim.Circuit("CX 0 1\nMPP[tag] X0*Z1 !Y2\nM(0.01) !4\nCX rec[-1] 5\nDETECTOR(1, 2) rec[-1]")
cases = [(op.name, op.targets_copy(), op.gate_args_copy(), op.tag) for op in circuit]

def construct() -> None:
    for name, targets, args, tag in cases:
        stim.CircuitInstruction(name, targets, args, tag=tag)

def append_and_index() -> None:
    for name, targets, args, tag in cases:
        new = stim.Circuit()
        new.append(name, targets, args, tag=tag)
        new[0]

print(timeit.timeit(construct, number=200) / timeit.timeit(append_and_index, number=200))
```

**Migration:**

1. Replace each call `_new_instruction(name, targets, args, tag)` in `qldpc.circuits.noise_model` by `stim.CircuitInstruction(name, targets, args, tag=tag)`.
2. Delete `common._new_instruction` and `common_test.test_new_instruction`.

**Check:** `SI1000NoiseModel(1e-3).noisy_circuit(stim.Circuit.generated("surface_code:rotated_memory_z", distance=11, rounds=11))` after `scheduling._get_instruction_operations.cache_clear()`.

<a name="sec-circuit-iteration"></a>
## Iterating over stim circuits

Iterating over a `stim.Circuit` has a large fixed cost, which adds up over the many small circuits of noise models, so `common._get_instructions` indexes the circuit instead.

**Trigger:** iterating is about as fast as indexing, so that this script prints at most 2 rather than about 80.

```python
import timeit
import stim

circuit = stim.Circuit("H 0\nCX 0 1")
iterate = timeit.timeit(lambda: list(circuit), number=1000)
index = timeit.timeit(lambda: [circuit[i] for i in range(len(circuit))], number=1000)
print(iterate / index)
```

**Migration:**

1. Replace each call of `common._get_instructions(circuit)` by `circuit`.
   Keep the loops over `range(len(circuit))` that read a `StimCircuitProtocol`, which declares no iterator.
2. Delete `common._get_instructions`.

**Check:** 200 calls of `SI1000NoiseModel(1e-3).noisy_circuit(stim.Circuit("H 0\nCX 0 1"))`.

<a name="sec-mpad-noise"></a>
## Explanations of MPAD noise and heralds

`stim.Circuit.explain_detector_error_model_errors` misplaces the noise of `MPAD`, and can then give other error mechanisms wrong circuit errors.
It also gives the flip of a herald no measurement record ([quantumlib/Stim#1147](https://github.com/quantumlib/Stim/issues/1147)).
So in a circuit with a noisy `MPAD`, the describer of `BoundedFaultPropagationCertificate` locates no circuit errors: `get_circuit_errors` raises a `ValueError`, and the printout shows error mechanisms by their instructions in the detector error model.
`_describe_location` names the flip of a herald without its record.

**Trigger:** Stim fixes quantumlib/Stim#1147, so that this script prints `MPAD 1` rather than `M 0`, and a record index rather than `None` for each `HERALDED_ERASE`.

```python
import stim

texts = [
    "R 0\nM 0\nMPAD(0.2) 0\nDETECTOR rec[-1]\nDETECTOR rec[-2]",
    "HERALDED_ERASE(0.2) 0\nDETECTOR rec[-1]",
]
for text in texts:
    for explanation in stim.Circuit(text).explain_detector_error_model_errors():
        for location in explanation.circuit_error_locations:
            measurement = location.flipped_measurement
            print(location.instruction_targets.gate, measurement and measurement.record_index)
```

**Migration:**

1. In `fault_propagation._ErrorMechanismDescriber`, delete `_locatable`, the check that raises in `get_circuit_errors`, and the branch of `describe` that skips Stim.
   Delete "or the circuit has a noisy MPAD" from `describe`'s docstring.
2. In `fault_propagation._describe_location`, delete the branch for heralds, and in `_get_size_and_iterations`, count a flip of a record only if `flipped_measurement` is not None.
   In `test_error_mechanism_descriptions_name_measurements_and_loops` of `fault_propagation_test`, expect the herald's flip as a flip of measurement 0.
3. Delete the `ValueError` from the **Raises** of `BoundedFaultPropagationCertificate.get_circuit_errors`, and the test `test_circuits_with_noisy_mpad_locate_no_circuit_errors`.
