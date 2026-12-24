# Computing the probability of passing post-selection

`evaluate_preparation` computes the probability that every selected detector parity matches its noiseless value.
This guide explains how Clifford circuits and circuits with commuting tagged rotations can use several threads without rounding the result.

<a name="sec-sharing-sums"></a>
## Sharing sums for Clifford circuits

For a noisy Clifford circuit, the calculation sums the probabilities of fault patterns that leave all selected detector parities unchanged.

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

<a name="sec-grouped-sums"></a>
## Grouped sums for commuting rotations

For each selected detector, multiply its parity observable by its noiseless eigenvalue so that a passing run gives $+1$.
The projector onto that outcome is half the sum of the identity and the signed observable.
Expanding the product of these projectors gives an average over all $2^r$ products of the $r$ selected parities, including the identity.

First omit noise and tagged rotations and pull a parity product back through the Clifford gates to the input.
Call the resulting Pauli $P$, before adjusting for the noiseless eigenvalue.
The grouped calculation requires each selected parity to be deterministic with the rotations omitted, so $P$ is diagonal on the computational basis.
Pull the signed Pauli axes of the tagged rotations back through the Clifford gates to the same input.
An axis $A$ is active if it anticommutes with $P$: its rotation pulls $P$ back to $(P+iAP)/\sqrt{2}$ instead of leaving it unchanged.
The axes commute with one another, so multiplying by one axis never changes which others are active.
Products with the same active set can therefore share the following expansion.

For $n$ active rotations, each subset $B$ of them gives a term $i^{|B|}A_B P/2^{n/2}$, where $A_B$ is the product of the chosen axes.
All input wires start in $|0\rangle$, so only diagonal terms contribute to the expectation.
Since $P$ is diagonal, the contributing subsets form the binary kernel of the matrix whose columns are the X parts of the active axes.
For these subsets, $A_B$ commutes with $P$ although each chosen axis anticommutes with it, so $|B|$ is even.
The diagonal products for a kernel basis have signs that multiply when subsets combine by symmetric difference, since the axes commute and square to the identity.
The sign of a term relative to $P$ is $s_B=i^{|B|}\langle 0|A_B|0\rangle$, including the phase for the combined subset.

Let $S=\sum_B s_B$ over the contributing subsets.
The noiseless expectation is $\langle 0|P|0\rangle S/2^{n/2}$, so determinism requires $S^2=2^n$.
Dividing by this noiseless eigenvalue cancels the sign of $P$ and gives each term the signed coefficient $s_B/S$, even when the rotations reverse the ideal parity.
Thus products in a group share the same coefficients.
Since $|S|$ is a power of two no larger than the limit of 256 contributing subsets, the weights $256s_B/S$ are integers.

At each noise channel the sign of a term depends on the commutations of the error with the parity product and with the chosen axes of rotations **after** that channel, all propagated to the channel.
If any outcome changes the sign, exactly half of the $m+1$ Pauli labels do: the sign change is a nonzero binary linear function of the label.
With total error probability $p$ spread equally over the $m$ nonidentity labels, the mean sign is then $1-(m+1)p/m$.
Otherwise the mean sign is one.
Independent channels multiply these mean signs, so each exponent counts the channels with the same factor that can change the term's sign.

The calculation combines terms with the same exponents into one signed integer weight per key.
Each key packs the exponents of the noise factors into successive groups of bits.
For each distinct factor $a_i/b_i$ other than one, let $d_i$ count the channels with that factor retained after measurement deferral.
Deferral drops a noise channel when the next non-noise operation on each of its targets is a reset.
For example, a Hadamard gate between a single-qubit error and a reset on the same qubit keeps the channel in the count, even if it cannot affect any selected parity.
The key reserves enough bits to represent $d_i$ even if the actual exponent is always zero.
Exponent $e$ contributes $a_i^e b_i^{d_i-e}$ to the numerator at the common denominator $D=\prod_i b_i^{d_i}$.
Each worker tabulates these products modulo its assigned modulus by building the powers of $b_i$ backwards and the powers of $a_i$ forwards.
This avoids division even when the denominator shares a divisor with the modulus.

Sorting the keys places terms with the same high bits together.
Only open prefixes need accumulators, one per level, since the keys with any given prefix are consecutive.
When the next key differs in that prefix, the accumulator holds the entire sum for that prefix after eliminating the lower exponents.
Multiply it by the table entry for the next exponent, add the result to the next accumulator, and clear the old one.
Process the exponents from low to high and finish all open sums after the last key.
The caller records the table indices once for all moduli.
Workers retain their partial sums across chunks of keys.

For signed weights $w_k$, the numerator has magnitude at most $B=D\sum_k |w_k|$ because $|a_i|\le b_i$.
The product $M$ of the moduli must strictly exceed $2B$ to distinguish all integers in $[-B,B]$.
The caller subtracts $M$ from a reconstructed value above $M/2$ and checks the bound before dividing by $D$.
Dividing the weighted sum by $256\cdot 2^r$ removes the weight scale and averages over the parity products.

Grouping at most $2^{21}$ terms of weight at most 256 in magnitude leaves the sum of absolute weights at most $2^{29}$.
Each modulus lies between $2^{28}$ and $2^{29}$, so adding twice the modulus puts each weight in $[0,2^{31})$ without changing its residue.
Table entries and reduced sums are below $2^{29}$.
Each multiply and add therefore stays below $2^{60}+2^{29}$ and fits in a signed 64-bit integer.

<a name="sec-thread-requirements"></a>
## Requirements on threads

* The calling thread checks the input, plans all table sizes and work, and reads the thread count before it starts workers.
  The same limits apply with any number of threads.
* The caller assigns work through `qldpc.codes.distance._threads`.
  Workers must not read the search tuning, call parallel Numba code, or start another pool.
  The shared indices, moduli, and coefficients are read-only until all workers return.
  Only one worker writes each residue.
* Workers check for cancellation between moduli.
  The caller reconstructs the result in modulus order only after every worker returns successfully.
  A worker exception must propagate instead of producing a probability from incomplete results.

### Clifford tables

A stage processes one distinct span of detector flip masks.
A decomposition of a retained output is a pair of masks, one from the input table and one from the current span, whose XOR gives that output.
The calculation budgets one product per decomposition, even when masks in a coset share a product.

* Each table entry requires at least one of the budgeted decompositions.
  The first and last tables have one entry each, so the sums of all input and all output sizes are equal.
  Each coset consumes at least one input.
* Each worker owns two private tables, including a zero entry for absent inputs.
* With at most 262,144 decompositions and 256 stages, the three index arrays use at most $4(4\cdot262144+2\cdot256)$ bytes.
  At most 586 moduli suffice for a 16,384-bit denominator because each modulus exceeds $2^{28}$.
  The two coefficients per stage, moduli, and results use at most $8\cdot586(2\cdot256+2)$ bytes.
  At most four workers together use $4\cdot2\cdot8193\cdot8$ bytes of table storage.
  These counts cover numeric array contents, not Python objects, compilation, or process memory.

### Signed sums

* The caller first checks the work and storage limits for evaluation with Python integers.
  Only long sequences of prefixes with wide numerator bounds qualify for modular evaluation.
  If compilation is disabled, the modulus search falls short, or the extra work or storage exceeds its limit, the caller uses Python integers without starting workers.
* Let $N$ count keys, $P$ completed prefixes, $L$ distinct factors, $E=\sum_i(d_i+1)$ table entries, $R$ moduli, and $W$ workers.
  The modular calculation admits at most $2^{21}$ keys, $2^{24}$ prefixes, 64 factors, 2,112 entries, 640 moduli, and four workers.
  The caller checks every decoded exponent before workers use the shared indices.
* The work limit is $2^{33}$ steps.
  The charge $N(L+6)+P+(R+1)(N+P+4E+4L+4)$ covers passes over the keys, prefix decoding, and all scans, including a spare scan for caller setup.
  Separately, the limits on the number of channels and the sum of squared denominator widths bound the sum of widths by $2^{17}$ bits.
  The caller tries at most 8,192 modulus candidates and uses at most 640 modular inverses for reconstruction.
* The numeric storage limit is 96 MiB.
  The charge is $\max(28N,21N+2P)+16R(L+1)+8(2L+1+W(E+L+1))$ bytes plus 8 MiB for small temporaries.
  Keys, weights, and adjacent differences coexist with either widened weights or prefix counts and table indices.
  The remaining terms cover coefficients, scheduling and result slots, widths, offsets, and all workers' private tables and accumulators.
  The limit does not cover Python objects, compilation, or process memory.
* Workers only read the shared weights and prefix counts.
  They check for cancellation before and after each chunk of at most 4,096 keys, including at most 262,144 transfers and one table setup.
  A worker publishes its residue only after consuming the entire index sequence.
  An incomplete calculation must not trigger reconstruction or a serial retry.
