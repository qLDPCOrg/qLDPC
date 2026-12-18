---
title: 'qLDPC: A Python toolkit for constructing and analyzing quantum error-correcting codes'
tags:
  - Python
  - quantum computing
  - quantum error correction
  - coding theory
  - quantum LDPC codes
authors:
  - name: Michael A. Perlin
    orcid: 0000-0002-9316-1596
    corresponding: true
    affiliation: 1
affiliations:
  - name: Global Technology Applied Research, JPMorganChase, New York, NY, United States
    index: 1
date: 18 December 2026
bibliography: paper.bib
---

# Summary

Quantum computers are prone to errors, and quantum error-correcting codes protect quantum information by encoding it redundantly across many physical qubits, so that errors can be detected and corrected.
`qLDPC` is a Python toolkit for constructing and analyzing quantum stabilizer and subsystem codes over finite fields, including the quantum low-density parity-check (qLDPC) codes [@breuckmann2021quantum] that first motivated the library.
`qLDPC` builds dozens of code families from the literature, accepts user-defined codes, and computes or bounds code properties such as distance and logical operators.
For qubit stabilizer codes, `qLDPC` also builds circuits that simulate error correction on noisy hardware, for established tools to sample and decode.
This paper describes `qLDPC` version 0.5.1.

# Statement of need

Research on quantum error correction repeatedly needs the same routines: building codes from published constructions, finding their logical operators and code parameters, and turning them into circuits for simulation and decoding.
`qLDPC` aims to standardize these routines with shared implementations and conventions, and to lower the barrier to building and studying codes with mathematically involved algebraic constructions.
For example, `qLDPC` builds bivariate bicycle codes [@bravyi2024high] from two polynomials, and lifted-product codes [@panteleev2022quantum] from matrices over group algebras, rather than from hand-built check matrices.
Built-in and user-defined codes share routines for logical operators, Tanner graphs, and code distances, and qubit stabilizer codes integrate directly with `Stim` [@gidney2021stim] and off-the-shelf decoders.
Even as AI assistants make such algebraic constructions more accessible, we expect standard implementations to remain valuable: they spare researchers and their assistants from re-implementing the same routines with subtly different conventions, make results easier to compare, check, and reproduce from a pinned version, and concentrate testing in one place, so that each fix benefits every user.
`qLDPC` is intended for researchers and students of quantum error correction.

# State of the field

Quantum error correction already has mature open-source tools for circuit simulation, decoding, and computer algebra, and `qLDPC` is designed to work alongside them.
`Stim` is a standard tool for constructing and simulating stabilizer circuits, and its companion `Sinter` [@sinter] samples and decodes them at scale.
Libraries such as `ldpc` [@roffe2020decoding; @roffe_ldpc], `PyMatching` [@higgott2025sparse], Tesseract [@beni2025tesseract], and Frontier [@leverrier2026approximating; @frontier_software] focus on decoding.
The GAP computer algebra system [@gap] provides finite groups, and its GUAVA [@guava] and QDistRnd [@pryadko2022qdistrnd] packages provide classical codes and randomized bounds on quantum code distances.
The built-in codes of `qecsim` [@tuckett_qecsim] and `PanQEC` [@panqec] are mostly topological.
QUITS [@kang2025quits] simulates circuits for several qLDPC families and for user-supplied check matrices, and `tqec` [@suau2026tqec] compiles surface-code computations.
The open-source tool closest in scope to `qLDPC` is `QuantumClifford.jl` [@quantumclifford], a Julia stabilizer simulator.
Its error-correction modules include lifted-product and bivariate bicycle codes, syndrome-measurement circuits for any stabilizer code, and exact distances of Calderbank--Shor--Steane (CSS) qubit codes.

`qLDPC` differs in centering on a common code object, which covers subsystem codes and codes over any finite field, and in supplying the Python tools above with codes, circuits, noise models, and decoder interfaces.

# Software design

**One data model for all codes.**
`qLDPC` represents every code by a matrix of its checks, and CSS codes by separate matrices of X-type and Z-type checks.
Built-in code families are subclasses of general code classes: they construct these matrices, inherit general analysis methods, and add family-specific methods.
Check matrices are dense `galois` arrays [@hostetter2020galois] over any finite field, so the same code paths serve qubits, prime-dimensional qudits, and Galois qudits [@ketkar2006nonbinary], although the circuit tools are restricted to qubits.

**Algebra close to the literature.**
`qLDPC` implements the groups, rings, and chain complexes in which many constructions are stated, along with ring-valued arrays that lift to block matrices.
Accordingly, `BPCode` [@breuckmann2021balanced] takes two classical codes and symmetries that they share, `LPCode` [@panteleev2022quantum] takes ring-valued matrices, and `QTCode` [@leverrier2022quantum] takes group subsets and local codes, matching the defining inputs in their source papers.

**Distances.**
`qLDPC` implements two strategies for computing the exact distance of binary codes: a Brouwer--Zimmermann search [@grassl2006searching], and a search over connected error supports [@dumer2017distance; @lee2026design].
Both strategies are multithreaded and compiled with Numba [@lam2015numba], and by default heuristics select one of these strategies or exhaustive enumeration.
Nonbinary codes compute distance with exhaustive enumeration.
As exact searches can take exponential time, `qLDPC` also offers randomized upper bounds from decoders (for classical and CSS codes), QDistRnd (for stabilizer codes), or a GPU-based estimator (for binary CSS codes).
`qLDPC` also uses the distance-finding engines to compute exact fault distances for noisy circuits and certify bounded fault propagation [@gottesman2010introduction] in state-preparation circuits.

**Circuits, noise models, and decoders.**
Circuit tools in `qLDPC` output standard `Stim` circuits, and built-in or finely tuned custom Pauli noise models can add errors to any `Stim` circuit.
For decoding, a lightweight decoder specification constructs a chosen decoder for either a parity-check matrix (for code-capacity estimates) or a `Stim` detector error model (for circuit-level sampling with `Sinter`).
Supported decoders include those from `ldpc` [@roffe2020decoding; @roffe_ldpc], `PyMatching` [@higgott2025sparse], Relay-BP [@muller2025improved], Tesseract [@beni2025tesseract], and Frontier [@leverrier2026approximating; @frontier_software], as well as built-in and user-supplied decoders.

# Research impact statement

`qLDPC` has been on the Python Package Index since September 2023, and has continuous integration, an [API reference](https://qldpc.readthedocs.io/autoapi/index.html), and [example notebooks](https://qldpc.readthedocs.io/examples/index.html).

Ten works by groups other than the author's use `qLDPC` in four ways, as their text or companion code shows:

- **Building codes.**
  GFlowQEC [@batista2026gflowqec] uses the group algebras of `qLDPC` to build its search space of lifted-product codes over non-abelian groups, and PropHunt [@viszlai2026prophunt] uses `qLDPC` to build lifted-product and quantum Tanner codes.
  Four more works take bivariate bicycle codes from `qLDPC` [@zhang2026optimal; @chadwick2026cablecar; @yun2026computationally; @ye2026scalable], and @zhang2026optimal also take hypergraph-product codes from `qLDPC`.
- **A common code object.**
  HAL [@mathews2026placing] builds some of its code families on the code classes of `qLDPC`, and uses them to turn check matrices into Tanner graphs for placement and routing.
  The syndrome-circuit tools of PropHunt [@viszlai2026prophunt] and Auto-Stabilizer-Check [@zhang2026optimal] take `qLDPC` codes as input.
- **Distances and logical operators.**
  GFlowQEC [@batista2026gflowqec] computes or bounds the distances of some of its codes with exact searches and randomized upper bounds from `qLDPC`.
  The companion code of @xu2026distilling uses logical operators from `qLDPC`.
- **Circuits.**
  @zhou2026parallel build memory and surgery circuits with the syndrome-measurement schedule and noise model of `qLDPC`, and decode these circuits in `Sinter` through `qLDPC`'s interfaces to the Relay-BP and BP+LSD decoders.
  PropHunt [@viszlai2026prophunt] also decodes through `qLDPC`'s `Sinter` interface to BP+LSD.
  Pinball [@knapen2025pinball] applies a noise model from `qLDPC` to circuits generated by `Stim`.

At least two users of `qLDPC` contributed back: PropHunt's first author added circuit-level simulation tools and sliding-window decoding ([#257](https://github.com/qLDPCOrg/qLDPC/pull/257), [#398](https://github.com/qLDPCOrg/qLDPC/pull/398)), and the first author of Zhou et al. contributed the original lattice-surgery tools of `qLDPC` ([#581](https://github.com/qLDPCOrg/qLDPC/pull/581)).
The author's own research also uses `qLDPC` [@perlin2026annealing; @sullivan2026injection; @steinberg2026tailored; @omanakuttan2026magic; @perlin2026bootstrap].
The Error Correction Zoo [@eczoo] lists `qLDPC` as a software library for qLDPC codes.
The Unitary Foundation's QEC Challenge [@qldpcchallenge] lists `qLDPC` in its references, and its contributors reproduce some challenge codes with `qLDPC`; `qLDPC` can in turn load codes from the challenge.

# AI usage disclosure

Generative AI assistants have been used in developing `qLDPC` since mid-2026, including GitHub Copilot, Anthropic's Claude Opus models (versions 4.8, 5, and 5.5), and OpenAI's GPT models (versions 5.6, 6, and 6.1).
AI assistants have been used for code generation, refactoring, test writing, documentation, example notebooks, and code review.
The author and principal developer of `qLDPC` defined its scope, architecture, common code model, and scientific conventions before adopting AI assistance.
The author continues to make all core design decisions, set the direction of the project, and maintain the standards and review process through which contributions are evaluated and accepted.
AI-assisted changes must meet the same standards as other contributions; a human maintainer directs, validates, and approves each one through `qLDPC`'s documented review workflow, which may use AI agents and automated checks to assist review.
The author wrote this paper with an AI assistant (Claude Opus 5.5), which drafted the paper from the documentation and repository history of `qLDPC` and searched publications and public code for research that uses `qLDPC`; the author reviewed, edited, and restructured the draft in detail and verified its claims.

# Acknowledgements

`qLDPC` has grown through the contributions of many people.
We thank Tian-Gang Zhou, Tushant Mittal, Yuhao Liu, Tom Ginsberg, Joshua Viszlai, Tianyi Hao, Rich Rines, Michael Ontiveros, Judah Unmuth-Yockey, Joseph Sullivan, Cameron Booker, Jeffrey Larson, Casey Duckering, Abbas Bracken Ziad, Victory Omole, Bharath Thotakura, Ryan Kersten, and David Owusu-Antwi; the GitHub users SpyroL7, sdoygb, and REgonLevy; and everyone who has reported issues and suggested features.
We also thank Pranav Gokhale, whose executive support made `qLDPC` possible during the author's time at Infleqtion.
`qLDPC` received no dedicated funding, and the author declares no conflicts of interest.

# References

::: {#refs}
:::

# Disclaimer

This paper was prepared for informational purposes with contributions from the Global Technology Applied Research center of JPMorgan Chase & Co.
This paper is not a product of the Research Department of JPMorgan Chase & Co. or its affiliates.
Neither JPMorgan Chase & Co. nor any of its affiliates makes any explicit or implied representation or warranty and none of them accept any liability in connection with this paper, including, without limitation, with respect to the completeness, accuracy, or reliability of the information contained herein and the potential legal, compliance, tax, or accounting effects thereof.
This document is not intended as investment research or investment advice, or as a recommendation, offer, or solicitation for the purchase or sale of any security, financial instrument, financial product or service, or to be used in any way for evaluating the merits of participating in any transaction.
