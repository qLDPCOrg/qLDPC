# qLDPC

`qLDPC` is a Python toolkit for constructing and analyzing finite-size [quantum low-density parity-check codes](https://errorcorrectionzoo.org/c/qldpc), as well as stabilizer and subsystem codes more broadly.
It provides shared implementations and scientific conventions that researchers and their AI assistants can inspect, combine, and extend.

Most code-level tools work over arbitrary finite fields.
Circuit tools currently only support binary codes.

<a name="sec-goals"></a>
## 🎯 Goals

- **Enable exploration.**
  Favor small, composable tools and extension points that let users quickly investigate and prototype new ideas.
- **Make scientific meaning explicit.**
  Expose conventions, assumptions, and limitations, and distinguish exact results, bounds, estimates, and trusted inputs.
- **Support checking and reproduction.**
  Provide independent evidence for maintained behavior and make the configuration needed to interpret and reproduce experiments clear.
- **Support learning.**
  Use small examples and explanations to connect computations to ideas, literature, and implementations.

## ✨ A few things to try

- **Code families.**
  Construct surface, toric, hypergraph-product, lifted-product, bivariate-bicycle, quantum Tanner, and many other code families, as well as classical codes such as Hamming and Reed-Muller codes.
- **Distance calculations.**
  Compute exact distances of binary codes with an [optimized Brouwer-Zimmermann search](https://github.com/qLDPCOrg/qLDPC/blob/main/src/qldpc/codes/distance/brouwer_zimmermann.md) or a [connected-cluster search](https://github.com/qLDPCOrg/qLDPC/blob/main/src/qldpc/codes/distance/connected_cluster.md), which can be much faster on quantum codes with sparse checks.
  Bound code distance using [QDistRnd](https://arxiv.org/abs/2308.15140) or [`sqetch`](https://github.com/a7b/yarn/tree/main/sqetch).
- **Code structure and analysis.**
  Work with check matrices, Tanner graphs, canonical logical operators, subsystem gauge operators, and code-capacity error estimates.
- **Circuits and decoding workflows.**
  Build memory experiments, encoding circuits, noise models, and state-preparation diagnostics; decode with Sinter or sliding-window decoders; compute exact fault distances and certify bounded fault propagation; or search for transversal Clifford gates.
- **Algebraic tools.**
  Work with finite groups, rings, and chain complexes, with optional GAP integration.

The [example notebooks](https://qldpc.readthedocs.io/examples/index.html) cover (among other things) code construction, custom noise models, circuit-level logical error rates, and fault-tolerance certificates.

## 🚀 Quickstart

```python
from sympy.abc import x, y

from qldpc import codes

# the [[144, 12, 12]] bivariate bicycle "gross code", also built by codes.GrossCode()
code = codes.BBCode({x: 12, y: 6}, x**3 + y + y**2, y**3 + x + x**2)

print(code)
print("physical qubits:", len(code))
print("logical qubits:", code.dimension)
```

### A subsystem lifted-product code

This example builds a [subsystem lifted-product code](https://arxiv.org/abs/2404.18302) from a matrix over the group algebra `GF(2)[C₅]`.

```python
from qldpc import abstract, codes

group = abstract.CyclicGroup(5)
ring = abstract.GroupRing(group)
x = ring.generators[0]

repetition = abstract.RingArray.build(
    [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]],
    ring,
)
connections = abstract.RingArray.build(
    [[0, x, 0, 0], [0, 0, x, 0], [0, 0, 0, x]],
    ring,
)
code = codes.SLPCode(repetition + connections)

print("physical qubits:", len(code))            # 80
print("logical qubits:", code.dimension)        # 5
print("gauge qubits:", code.gauge_dimension)    # 45
```

## 📦 Installation

qLDPC requires Python 3.11 or later:

```bash
python -m pip install qldpc
```

The standard installation includes the `ldpc` and `pymatching` decoders.
See the [installation guide](https://qldpc.readthedocs.io/installation.html) for optional decoders, GAP integration, matrix automorphisms, and GPU distance estimation with `sqetch`.
For a development checkout, follow the [development installation instructions](https://qldpc.readthedocs.io/contributing/index.html#development-installation).

## 🧭 Find your way around

| Goal | Start here |
| --- | --- |
| See what each package does and how the packages fit together | [Library map](https://qldpc.readthedocs.io/library_map.html) |
| Learn the concepts through runnable examples | [Examples](https://qldpc.readthedocs.io/examples/index.html) |
| Browse code families, functions, and exact signatures | [API reference](https://qldpc.readthedocs.io/autoapi/index.html) |
| Construct and analyze a code | [qLDPC basics](https://qldpc.readthedocs.io/examples/basics.html) |
| Estimate logical error rates | [Logical-error-rate examples](https://qldpc.readthedocs.io/examples/index.html#examples-logical-error-rates) |
| Build memory circuits or noise models | [Circuit examples](https://qldpc.readthedocs.io/examples/index.html) |
| Change or extend qLDPC safely | [Contributing guide](https://qldpc.readthedocs.io/contributing/index.html) |

## ⚠️ Limitations and caveats

qLDPC is research software.

- Circuits returned by `get_encoding_circuit` are not fault-tolerant.
  Fault-tolerant encoding is tracked in [issue #327](https://github.com/qLDPCOrg/qLDPC/issues/327).
- Exact distance calculations, fault-tolerance certificates, and transversal-gate searches can take exponential time.
  To keep each exact distance search or certification on one thread when many run at once, see `help(qldpc)` (the [reference of `qldpc`](https://qldpc.readthedocs.io/autoapi/qldpc/index.html)); to choose a method when a search is slow, see [`qldpc.codes.distance.DistanceMethod`](https://qldpc.readthedocs.io/autoapi/qldpc/codes/distance/distances/index.html#qldpc.codes.distance.distances.DistanceMethod).
- Features that use GAP may run GAP as a separate process, access the network, copy text to the clipboard, or ask on standard input, such as before installing a GAP package.
- Code lookups such as `QuditCode.from_qecdb_id` access online resources and cache results on disk; pass `refresh=True` to fetch the latest data.
- Everything under `qldpc.experimental` has an unstable public API and may change without deprecation, so pin the qLDPC version if you depend on it.
  Lattice-surgery support in `qldpc.experimental.surgery` still awaits expert review, so validate its results independently.

## 📚 Documentation and support

- [Documentation](https://qldpc.readthedocs.io/)
- [Examples](https://github.com/qLDPCOrg/qLDPC/tree/main/examples)
- [API reference](https://qldpc.readthedocs.io/autoapi/index.html)
- [Contributing guide](https://qldpc.readthedocs.io/contributing/index.html)
- [Issue tracker](https://github.com/qLDPCOrg/qLDPC/issues)

Questions, feedback, and ideas are welcome through [GitHub issues](https://github.com/qLDPCOrg/qLDPC/issues/new) or by email at [mika.perlin@gmail.com](mailto:mika.perlin@gmail.com).

<a name="sec-ai-usage"></a>
## AI usage

AI assistants are used in qLDPC's development and maintenance.
Human maintainers direct and approve changes, but may rely on AI-assisted review and automated checks rather than reviewing every implementation detail.
AI-assisted contributions are held to the same [standards for scientific correctness, testing, documentation, and compatibility](docs/source/contributing/standards/index.rst) as other contributions.
Project maintainers remain responsible for accepting contributions and communicating their assumptions and limitations.

## ⚓ Attribution

If you use qLDPC in your work, please cite it as in [`CITATION.cff`](https://github.com/qLDPCOrg/qLDPC/blob/main/CITATION.cff), or with the following:

```bibtex
@misc{qLDPC,
  author       = {Perlin, Michael A.},
  title        = {{qLDPC}},
  year         = {2023},
  howpublished = {GitHub},
  url          = {https://github.com/qLDPCOrg/qLDPC}
}
```

```text
Perlin, M. A. (2023). qLDPC. GitHub. https://github.com/qLDPCOrg/qLDPC
```

qLDPC is distributed under the [Apache License 2.0](https://github.com/qLDPCOrg/qLDPC/blob/main/LICENSE).
