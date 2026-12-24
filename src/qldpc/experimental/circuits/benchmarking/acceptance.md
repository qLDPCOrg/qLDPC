# Computing the probability of passing post-selection

For a noisy Clifford circuit, `evaluate_preparation` sums the probabilities of fault patterns that leave all selected detector parities unchanged.
This guide explains how the calculation can use several threads without rounding that sum.

<a name="sec-sharing-sums"></a>
## Sharing sums

A channel has $m$ equally likely alternatives to the identity with total probability $p$.
Including the identity, the $m+1$ Pauli labels form a binary vector space.
Their detector flips are a linear image, so each mask in the image has the same number of preimages.
The distribution of masks is therefore the point mass at zero times $1-(m+1)p/m$, plus the uniform distribution on the image times $(m+1)p/m$.
This is a linear combination, not necessarily a mixture with positive coefficients.
For independent channels with the same image the point coefficients multiply, since adding an independent uniform mask makes the sum uniform.

The calculation keeps a table of partial masks and their weights.
Adding a uniform mask spreads the mass of each coset evenly among its members.
For each coset the algorithm therefore needs only a sum of old weights and the old weight at each output mask.
It keeps an output only if the remaining channels can cancel it, as determined by membership in their combined span.
After the last channel only the zero mask remains.

<a name="sec-exact-arithmetic"></a>
## Exact arithmetic

Write the probability as an integer numerator over a common denominator.
For large tables and wide integers the caller records the input and output indices of each coset once and evaluates these sums and products modulo several pairwise coprime integers.
The product of the moduli must exceed the denominator, since the numerator can equal it.
The Chinese remainder theorem then gives the exact numerator.
The calculation never divides by a channel denominator modulo an integer.
If the bounded search for moduli falls short, the caller uses Python integers directly.

Each modulus is below $2^{29}$.
Each coset has at most 16 inputs because a channel acts on at most two qubits.
Reducing both coefficients to nonnegative residues bounds each intermediate by $17\cdot 2^{58}<2^{63}$, including the point contribution.

<a name="sec-thread-requirements"></a>
## Requirements on threads

A stage processes one distinct span of detector flip masks.
A decomposition of a retained output is a pair of masks, one from the input table and one from the current span, whose XOR gives that output.
The calculation budgets one product per decomposition, even when masks in a coset share a product.

* The calling thread checks the input, plans all table sizes and work, and reads the thread count before it starts workers.
  The same limits apply with any number of threads.
  Each table entry requires at least one of the budgeted decompositions.
  The first and last tables have one entry each, so the sums of all input and all output sizes are equal.
  Each coset consumes at least one input.
* The caller assigns work through `qldpc.codes.distance._threads`.
  Workers must not read the search tuning, call parallel Numba code, or start another pool.
  The shared indices, moduli, and coefficients are read-only until all workers return.
  Only one worker writes each residue, and each worker owns two private tables, including a zero entry for absent inputs.
* With at most 262,144 decompositions and 256 stages, the three index arrays use at most $4(4\cdot262144+2\cdot256)$ bytes.
  At most 586 moduli suffice for a 16,384-bit denominator because each modulus exceeds $2^{28}$.
  The two coefficients per stage, moduli, and results use at most $8\cdot586(2\cdot256+2)$ bytes.
  At most four workers together use $4\cdot2\cdot8193\cdot8$ bytes of table storage.
  These counts cover numeric array contents, not Python objects, compilation, or process memory.
* Workers check for cancellation between moduli.
  The caller reconstructs the result in modulus order only after every worker returns successfully.
  A worker exception must propagate instead of producing a probability from incomplete results.
