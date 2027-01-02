# Certifying bounded fault propagation in Clifford+T state-preparation circuits

This guide proves that `qldpc.experimental.circuits.non_clifford.certify_bounded_fault_propagation` gives an exact answer whenever it returns.
The certifier checks whether every accepted fault up to the requested weight leaves a residual error no heavier than the fault itself.
The [certificate](#sec-certificate) either confirms this bound or reports a violation of minimum fault weight.

A [sufficient test](#sec-positive-search) can prove the full bound but cannot report a violation.
If the test is inconclusive, the certifier [lists candidates](#sec-listing) in order of increasing fault weight, starting at one.

The proof of exactness has two parts.
For [one fault](#sec-analysis), the certifier uses the [noiseless output code](#sec-output-code) to test the residual weight on every accepted branch.
For [the search](#sec-lightest), we show that the rules for selecting candidates retain **every lightest violation** and that each reported counterexample is a violation [realized on distinct channels](#sec-closing).
The search need not visit every accepted fault.
A report cap can stop it before it reports all inequivalent lightest violations.

<a name="sec-bound"></a>
## The bound on the prepared state

The quantum outputs are the qubits that the circuit passes to the rest of the algorithm.
We call these the **data qubits**.
Write $|\psi\rangle$ for their noiseless state.
A certificate concerns this state, not whether it is the intended logical state.

`get_circuit_error_propagation_table` first rewrites the circuit to defer measurements.
When deferring resets, it drops a noise target group if every qubit in the group is reset before anything other than noise acts on it.
It represents a readout flip by an X error on the qubit holding the measurement record.
In the rewritten circuit, each target group of a supported Pauli noise instruction is a separate **channel**, except that `I_ERROR` and `II_ERROR` contribute no channels.
A **circuit error** is a nonidentity Pauli outcome with positive probability in such a channel.
A **fault** $F$ of weight $w$ specifies $w$ circuit errors on distinct channels.
Apply those errors and no others.
This differs from the [Clifford certifier's fault model](../../../circuits/certification/fault_propagation.md#sec-faults), which counts mechanisms of a detector error model.

The **acceptance probability** is the probability that no selected detector fires, given those errors.
It is not the probability of the fault under the noise model.
A fault is **accepted** if this probability is positive.
By default the certifier selects only the flag detectors it adds, so without added flags it selects none.

For a Pauli string $E$ with X and Z supports $x$ and $z$, physical weight counts $|x\cup z|$ and CSS weight counts $\max(|x|,|z|)$.
CSS weight is available only when the Pauli stabilizer group of $|\psi\rangle$ admits pure-X and pure-Z generators.
It is then the default; otherwise the certifier uses physical weight.
Using the chosen weight throughout, define

$$
V_r=\operatorname{span}\lbrace E|\psi\rangle:\operatorname{wt}(E)\le r\rbrace.
$$

The **residual weight** of an accepted fault is the least $r$ for which the support of the accepted output state lies in $V_r$.
The state can be a superposition of several such Pauli images, or a mixture after other qubits are discarded.
No single Pauli need undo the fault.
Let $w_{\max}$ denote the requested `max_weight`.
For each accepted fault of weight $1\le w\le w_{\max}$, the certificate requires residual weight at most **$w$**, not merely at most $w_{\max}$.

<a name="sec-example"></a>
### A readout error can hide a damaging branch

Take qubits 0 to 2 as outputs and select the one detector in this circuit.
The two tagged instructions are opposite rotations by $\pi/4$ about $X_0 X_1 X_2$.

```stim
X_ERROR(0.1) 3
R 3
SPP[T] X0*X1*X2
REPEAT 2 {
    Z_ERROR(0.01) 1 0
    TICK
}
SPP_DAG[T] X0*X1*X2
CX 0 3
MR(0.02) 3
DETECTOR rec[-1]
```

For this Stim circuit, `certify_bounded_fault_propagation(circuit, max_weight=2, post_select=True)` selects the detector and uses the default outputs 0, 1, and 2.
The reset erases the initial error on qubit 3, so that channel contributes no circuit error.
Without faults the rotations cancel and the data end in $|000\rangle$.
A single Z error in the loop anticommutes with the rotation axis.
Moving it past the second rotation reverses the angle, so the rotations now add rather than cancel.
The resulting $\pi/2$ rotation produces a superposition of $|000\rangle$ and $|111\rangle$ with amplitudes of equal magnitude.
The CX maps the two terms to states with opposite values of qubit 3, so the readout distinguishes them.

With an accurate readout, only $|000\rangle$ is accepted.
With a readout flip as well, only $|111\rangle$ is accepted.
Both faults have acceptance probability $1/2$, but their residual weights are 0 and 3: reaching $|111\rangle$ requires X support on all three data qubits.
The readout flip alone is rejected.
Thus the circuit passes the test at fault weight one and fails at weight two.
Without post-selection it fails at one.

<a name="sec-propagation"></a>
## Describing a fault at the output

The [propagation table](circuit_error_propagation.py) uses a circuit with measurements deferred to the end.
Work just before those measurements, including the qubits that hold the records.
Each T gate denotes one tagged rotation $R_{\pi/4}(a)$, with $R_\theta(a)=\exp(-\mathrm{i}\theta a/2)$ for a signed Hermitian Pauli string $a$.
Index occurrences separately, even when their axes coincide.

Remove the noise and the T gates to obtain the **Clifford skeleton** $D$.
Moving each rotation to the end through the later Clifford gates conjugates its axis by those gates.
Write $a_\ell$ for the resulting **end-frame axis** and $W$ for the product of the rotations in circuit order, later factors on the left.
The noiseless joint output is $|\Psi\rangle=W|s\rangle$, where $|s\rangle=D|0\cdots0\rangle$ has signed stabilizer generators $S_i=D Z_i D^\dagger$.

For a circuit error $E$ at location $t$, its **skeleton Pauli string** is $P=D_{\gt t} E D_{\gt t}^\dagger$, where $D_{\gt t}$ is the part of the skeleton after $t$.
Let $W_{\gt t}$ contain just the rotations after $t$, in their original order.
The noiseless unitary after $t$ is $W_{\gt t}D_{\gt t}$, so the error acts at the output as $W_{\gt t}P W_{\gt t}^\dagger$.
For several errors multiply these operators in time order, with later errors on the left.
Equivalently, in the product of end-frame rotations, insert each $P$ at the position of its error.
Commuting a Pauli past a rotation negates the angle exactly when the Pauli anticommutes with the axis.
The two directions of this operation give different useful descriptions.

<a name="sec-output-signatures"></a>
### Moving the Paulis toward the input

Moving each $P$ to the right, toward $|s\rangle$, flips the signs of the **earlier** rotations whose axes anticommute with $P$.
These bits, followed by the anticommutation bits of $P$ with the $S_i$, form the **output signature** of the error.
Throughout, bits add modulo two and sets of occurrences add by symmetric difference $\oplus$.

The sum of the earlier-rotation bits determines every sign in the modified rotation product, without reordering any rotations.
The sum of the stabilizer bits determines the state to which that product is applied: it gives all eigenvalues of the independent $S_i$ after applying the product of the skeleton Paulis to $|s\rangle$.
Hence equal sums of output signatures give equal joint states up to phase, **even for noncommuting axes**.
The converse need not hold.

<a name="sec-flip-sets"></a>
### Moving the Paulis toward the output

The **flip set** of an error instead records the **later** T gates whose axes anticommute with $P$.
For one error, moving $P$ to the left in $W_{\gt t}P W_{\gt t}^\dagger$ negates precisely those rotations.
Even if only the later axes commute with each other, the unflipped rotations cancel against their inverses and each flipped rotation contributes a rotation by $-\pi/2$.

Moving the Paulis to the left gives their product $P_F$ and negates the rotations in the sum $L$ of their flip sets.
Assume from here on that all end-frame axes commute, as the certifier requires.
For a set $N$ of occurrences put $R_N=\prod_{\ell\in N}R_{\pi/2}(a_\ell)$.
Changing a rotation from $\pi/4$ to $-\pi/4$ adds a rotation by $-\pi/2$, so the faulty joint state is

$$
P_F W \sigma_L,\qquad \sigma_L=R_L^\dagger |s\rangle.
$$

In particular, even when $P_F$ commutes with a detector, the rotations in $R_L^\dagger$ can affect its outcome.
The [readout example](#sec-example) exhibits precisely this effect.

<a name="sec-output-code"></a>
## The noiseless output code

`get_output_code` needs the **full** signed Pauli stabilizer group of $|\Psi\rangle$.
Keeping only the skeleton stabilizers that commute with every axis can miss generators.
For example, two T gates about Z turn $|+\rangle$ into a Y eigenstate, yet the only nonidentity skeleton stabilizer, X, anticommutes with Z and would be dropped.

Write $A(P)$ for the set of occurrences whose axes anticommute with a Pauli string $P$, and $a_B=\prod_{\ell\in B}a_\ell$.
For Hermitian $P$,

$$
W^\dagger P W=P R_{A(P)}.
$$

Thus $P$ stabilizes $|\Psi\rangle$ up to sign exactly when $R_N|s\rangle$ is proportional to $P|s\rangle$ for $N=A(P)$.
We first find the possible sets $N$, then the signs.

<a name="sec-stabilizer-sets"></a>
### Which sets of axes occur

Let $C_{\ell i}$ be 1 if $a_\ell$ anticommutes with $S_i$, and 0 otherwise.
Column $i$ is $A(S_i)$.
The sets $B$ for which $a_B$ stabilizes $|s\rangle$ up to sign form $K=\ker C^\mathsf{T}$, since the $S_i$ specify a unique joint eigenstate.
The signs on $K$ multiply because the axes commute and square to the identity.
Extend this binary sign character from a basis of $K$ to the whole space, writing the sign as $\chi_B=\prod_{\ell\in B}\chi_\ell$ with $\chi_\ell\in\lbrace 1,-1\rbrace$.
An individual axis need not itself stabilize $|s\rangle$.

The state $R_N|s\rangle$ must be an eigenstate of every $S_i$.
For $B_i=N\cap A(S_i)$, conjugating $S_i$ by $R_N$ gives $\mathrm{i}^{|B_i|}S_i a_{B_i}$, where $\mathrm{i}$ is the imaginary unit.
These operators stabilize $R_N|s\rangle$.
They commute with every $S_j$ exactly when

$$
\sum_\ell N_\ell C_{\ell i} C_{\ell j}=0\pmod 2
\quad\text{for every }i,j.
$$

This condition is necessary, since anticommuting Paulis have no common eigenstate, and sufficient, since the conjugated generators specify a unique state.
It puts each $B_i$ in $K$ and, by taking $j=i$, makes $|B_i|$ even.
The eigenvalue of $S_i$ on $R_N|s\rangle$ is then $(-1)^{|B_i|/2}\chi_{B_i}$.

Choose a Pauli $P_N$ with exactly those sign changes on $|s\rangle$.
Such a Pauli exists because the skeleton generators are independent, and all choices differ by products of the $S_i$ up to phase.
For every $B\in K$, $a_B$ commutes with $R_N$, so its eigenvalue is unchanged on $P_N|s\rangle$.
Consequently $A(P_N)$ is orthogonal to $K$, hence lies in the column space of $C$.
Multiplying $P_N$ by a skeleton stabilizer changes $A(P_N)$ by an arbitrary element of that same space.
We can therefore realize $A(P)=N$ exactly when $N$ also lies in the column space of $C$.

Both conditions on $N$ are linear.
Choose one realizing Pauli for each basis vector of the solution space and add generators of the subgroup of skeleton stabilizers commuting with every axis.
These suffice: multiplying an output stabilizer by the appropriate basis representatives reduces its set $N$ to the empty set.
The test then reduces to $P|s\rangle\propto |s\rangle$, so only a skeleton stabilizer remains, up to phase.

<a name="sec-stabilizer-signs"></a>
### Recovering signs and restricting to data

To find the sign $\lambda$ in $P R_N|s\rangle=\lambda|s\rangle$, choose $B$ with $P a_B|s\rangle=\eta|s\rangle$ for a phase $\eta$.
There must be such a term in the expansion of $R_N$, since the overlap with $P|s\rangle$ is nonzero.
One can find a suitable $B$ by matching commutations with all $S_i$; it need not be a subset of $N$.

The vectors $a_B|s\rangle$ for different cosets of $K$ are orthogonal, since some $S_i$ distinguishes them.
Within one coset their relative signs are given by $\chi$.
Consequently the assignment $a_B|s\rangle\mapsto\chi_B$ defines a linear functional on their span.
Apply it to $R_N|s\rangle=\lambda\eta^{-1}a_B|s\rangle$ and use $R_{\pi/2}(a)=(I-\mathrm{i}a)/\sqrt{2}$ to obtain

$$
\lambda=\eta\chi_B\prod_{\ell\in N}\exp(-\mathrm{i}\pi\chi_\ell/4).
$$

These phases are eighth roots of unity, so their exponents suffice to compute the sign exactly.

Every detector must have a definite noiseless sign, even if it is not selected.
The same holds for Z on **each** qubit outside the data, including record qubits and qubits discarded by resets.
Membership of the operator or its negative in the signed group tests each requirement.
The outside qubits thus factor from the data in a known computational basis state.
Each generator commutes with these Z operators, so it acts on the outside qubits only as I or Z.
Multiply the generators by their signed outside Z factors to remove all outside support.
The resulting strings generate exactly the stabilizers of $|\psi\rangle$, since every data stabilizer extended by identity also stabilizes $|\Psi\rangle$.

<a name="sec-analysis"></a>
## Checking one fault

<a name="sec-branches"></a>
### Branches and signed acceptance

Consider these **measured Paulis**, with signs chosen so that the noiseless outcome is $+1$: selected detectors, Z on the outside qubits, and the independent data stabilizers $h_i$.
Their joint projections define the branches of the analysis.
They need not all be physical measurements of the circuit.
In particular, two different syndromes can occur even in a circuit with no readout.

For each measured Pauli $O$, the [sign construction](#sec-stabilizer-signs) gives a **proxy** proportional to $O a_B$ that stabilizes $|s\rangle$ with sign $+1$.
It has the same commutations with the axes as $O$.
On $a_J|s\rangle$ the proxy therefore has the same eigenvalue that $O$ has on $W a_J|s\rangle=a_J|\Psi\rangle$.
By linearity we can project $\sigma_L$ with the proxies and apply $W$ afterward.
If $y$ is the vector of proxy outcomes and $f$ records the anticommutations of $P_F$ with the measured Paulis, the physical outcome bits relative to their noiseless values are $f\oplus y$.

For each axis let $\kappa_\ell$ and $g_\ell$ be its anticommutation bits with the skeleton stabilizers and the measured Paulis, respectively, as column vectors.
The outcomes $y$ are uniform on an affine space

$$
A_L=v_L+\operatorname{rowspace}(M_L),\qquad
M_L=\sum_{\ell\in L}\kappa_\ell g_\ell^\mathsf{T}.
$$

To derive this distribution, use the reduction from outcome probabilities to Pauli expectations in equations (8) and (9) of Isaac H. Kim, [Extended detector error model](https://arxiv.org/abs/2612.09313v1), arXiv:2612.09313v1 (2026).
Take a parity $u$ of the proxies and let $B=\lbrace\ell\in L:g_\ell^\mathsf{T}u=1\rbrace$.
Conjugating the proxy product back through $R_L^\dagger$ multiplies it on the right by $\mathrm{i}^{|B|}a_B$.
Its expectation on $|s\rangle$ vanishes unless $M_L u=0$, equivalently $B\in K$.
In that case $|B|$ is even, since the proxy product and $a_B$ both stabilize $|s\rangle$ up to sign and must commute.
The parity is then fixed by

$$
u^\mathsf{T}v_L=|B|/2+|\lbrace\ell\in B:\chi_\ell=-1\rbrace|\pmod 2.
$$

These fixed parities specify the coset, and every other parity is unbiased, giving the uniform distribution.
Dropping the offset can change whether a fault is accepted.

To form $M_L$ for many flip sets, we can select skeleton coordinates once for all of them.
Read the rows of the matrix with columns $\kappa_\ell$ in skeleton order, keeping each row that is independent of the earlier rows.
Every omitted row is a sum of earlier rows, even after restricting to the axes in $L$ and multiplying by the matrix with rows $g_\ell^\mathsf{T}$.
The corresponding row of $M_L$ therefore reduces to zero when we process the rows in order.
Skipping it preserves the pivot order and the kernel of $M_L$.
The sets $B$ and the signs $\chi_\ell$ are unchanged, so the same fixed parities determine the offset.

Let $\pi$ keep just the selected detector coordinates, and write $C_L=\pi(A_L)=o_L+B_L$, with $B_L$ a linear space of detector outcome vectors.
The fault is accepted exactly when $\pi(f)\in C_L$.
If so, the probability is $2^{-\dim B_L}$, since every point of $C_L$ has the same number of preimages.
The accepted branches are precisely the $y\in A_L$ with $\pi(y)=\pi(f)$.
We can compute $C_L$ directly with the restricted columns $\pi(g_\ell)$: any detector parity in the preceding argument extends by zeros to a parity of all the measured Paulis.

<a name="sec-residual"></a>
### Residual weight in a syndrome sector

A **syndrome sector** consists of the accepted branches with the same data-stabilizer bits $z_h$ of $f\oplus y$.
Each $E|\psi\rangle$ has a definite data syndrome, the bits indicating which $h_i$ anticommute with $E$.
Syndrome projections therefore preserve $V_r$.
Projecting onto the outside Z outcomes gives the pure data components whose span is the support after discarding the outside qubits.
Thus membership in $V_r$ can be tested on each accepted branch separately, including its syndrome projection.

Let the code defined by the **full** Pauli stabilizer group of $|\psi\rangle$ have $k$ logical qubits.
For $k\gt 0$ the certifier computes the code distance $d$ and requires $2w_{\max}\lt d$.
For $k=0$ there is no distance check, even if the circuit was designed to prepare a logical stabilizer state in another code.

Two Paulis of weight at most $w_{\max}$ with the same syndrome differ by a stabilizer up to phase.
For physical weight their product has zero syndrome and weight at most $2w_{\max}$, too small to be a nontrivial logical operator.
For CSS weight apply this argument separately to the X and Z parts of the product: each has zero syndrome against the pure generators and support at most $2w_{\max}$.
For $k=0$ every zero-syndrome Pauli is already a stabilizer up to phase.

Hence the intersection of $V_{w_{\max}}$ with each syndrome subspace is zero- or one-dimensional.
A **light correction** for $z_h$ is a Pauli of that syndrome with weight at most $w_{\max}$.
Adding $k$ independent commuting logical operators to the checks gives a complete stabilizer basis, so a coset search can minimize the weight for any specified extension of $z_h$.
The $2^k$ extensions partition the errors of syndrome $z_h$, and at most one contains a light correction.
The general search tries all extensions by the logical X operators.

For a CSS code with pure X and Z checks and pure logical Z operators, the X parts of the logical X operators also complete the checks.
They commute with the checks and retain their pairings with the logical Z operators.
The search uses these pure X parts for CSS weight.
For $k\gt 1$ under these same hypotheses, two completions suffice for **either** weight:

1. Complete the checks with the pure X parts.
   Keep the bits of $z_h$ for Z checks and set all other bits, including the extension, to zero.
   Find any Pauli of CSS weight at most $w_{\max}$ with this syndrome and keep its X part $x$.
   If none exists, there is no light correction: the X part of any light correction would qualify.
2. Complete the checks with the logical Z operators.
   Extend the **full** $z_h$ by the commutations of $x$ with those operators.
   For any light correction $E$, the product of $x$ and the X part of $E$ has zero syndrome and weight at most $2w_{\max}\lt d$.
   It is therefore a stabilizer up to phase, so $E$ has exactly these extension bits.
   Find the minimum weight in the requested metric, if it is at most $w_{\max}$.

The second search includes every light correction and imposes the original syndrome.
For physical weight it minimizes the size of the union of the X and Z supports, without fixing the X support to that of $x$.
The correction's logical bits are its commutations with the original logical operators, including any Z support of the logical X operators.

If a light correction exists, let $m$ be its minimum possible weight and $E$ any such light correction.
The sector has residual weight $m$ if every branch in it lies on the ray of $E|\psi\rangle$, and otherwise its residual weight exceeds $w_{\max}$.
If no light correction exists, the weight also exceeds $w_{\max}$.
The largest sector weight determines the fault's residual weight.

<a name="sec-restoration"></a>
### Testing a correction

Let $\Pi_y$ project onto the proxy outcomes $y$ and let $z_o$ be the outside Z part of $f\oplus y$.
Applying $X_{z_o}$ on those outside qubits restores their noiseless values.
The data correction $E$ restores the branch precisely when, with $R=P_F E X_{z_o}$ up to phase,

$$
R R_{A(R)}\Pi_y\sigma_L\ \propto\ |s\rangle .
$$

Indeed, the branch before correction is $P_F W\Pi_y\sigma_L$.
Commute the Pauli factors up to phase and use $W^\dagger R W=R R_{A(R)}$.
Only Clifford rotations, Pauli projections, and Pauli strings remain, so the comparison can be made with signed stabilizers.
The commutation bits of $E X_{z_o}$ with the outside Z operators and the $h_i$ are the corresponding bits of $f\oplus y$.
Multiplying by $P_F$ adds $f$ again, leaving the corresponding bits of $y$ as the commutation bits of $R$.
Two such strings with the same commutations with the logical operators differ only by outside Z factors and data stabilizers, up to phase.
These preserve the noiseless output ray, so the test depends only on $L$, $y$, and those logical bits.

<a name="sec-single-label"></a>
### When the branch determines a single logical label

For a code with $k>0$ logical qubits, the certifier first tries to decide [whether the correction restores the branch](#sec-restoration) using only commutation bits.
The [signed acceptance test](#sec-branches) must first establish that the branch has nonzero probability.
The **single-label test** runs only after the certifier has checked the number of branches against `max_branches` and found a light correction.

The **logical label** of a Pauli string consists of its $2k$ commutation bits with the $k$ logical X operators followed by the $k$ logical Z operators.
Form two binary matrices with one column for each occurrence $\ell$ in the flip set $L$.
Column $\ell$ of $G$ is $g_\ell$, the commutations of $a_\ell$ with all measured Paulis, including Z on every outside qubit.
Column $\ell$ of $Q$ is the logical label of $a_\ell$.

Expand $\sigma_L=R_L^\dagger|s\rangle$ using $R_{\pi/2}(a)^\dagger=(I+\mathrm{i}a)/\sqrt{2}$.
Each term is proportional to $a_t|s\rangle$ for a subset $t$ of $L$, identified with its indicator vector.
The proxy outcomes of that term are $Gt$, since a proxy differs from its measured Pauli only by a phase and a product of axes that commute with $a_t$.
Thus $\Pi_y\sigma_L$ is a sum over solutions of $Gt=y$.
There is at least one solution, since this projection is nonzero.
The converse fails because signed terms can cancel, so solving $Gt=y$ cannot replace the signed acceptance test.

Suppose $\ker G\subseteq\ker Q$.
Then all solutions have the same label $Qt$, since their differences lie in $\ker G$.
For two solutions $t,t'$, the product $a_t a_{t'}$ therefore commutes with every measured Pauli and every logical operator.
It acts by I or Z outside the data and by a stabilizer up to phase on the data.
Thus it preserves the noiseless output ray, and since it commutes with $W$, it also preserves the ray of $|s\rangle$.
All surviving terms are proportional to $a_t|s\rangle$, so their nonzero sum is too.

Since $a_t$ commutes with $W$, the branch before correction is proportional to $P_F W a_t|s\rangle=P_F a_t|\Psi\rangle$.
The correction test therefore reduces to $R a_t|\Psi\rangle\propto|\Psi\rangle$.
Both $R$ and $a_t$ have the commutations specified by $y$ with the outside Z operators and the data stabilizers.
Their product restores the state exactly when the logical label of $R$ equals $Qt$.
A nontrivial logical Pauli cannot stabilize the data ray because the $h_i$ generate its full Pauli stabilizer group.

To find the label, the certifier reduces the columns of $G$ while carrying those of $Q$.
Each dependent column gives a kernel relation involving that column and earlier independent ones.
These relations form a basis of $\ker G$, so any nonzero label among them signals an ambiguity.
If every relation has zero label, reducing $y$ with the same columns gives the unique label $Qt$.
For $k>1$, the certifier uses the [general test](#sec-restoration) on ambiguity.

For $k=1$, the certifier can first try a linear map $T$ shared across flip sets, from measured bits to logical labels.
In circuit order, take the first linearly independent measured columns among **all** axis occurrences and assign each its logical label.
To extend this assignment linearly, represent each output bit as a parity mask on the measured bits.
Set the free coefficients of each mask to zero.
Mark every occurrence $\ell$ for which $T(g_\ell)$ differs from its logical label.
If $L$ avoids all marked occurrences, then $TG=Q$, even when the active columns are dependent.
On a supported branch, every solution of $Gt=y$ therefore gives $Qt=T(y)$.
The map does not determine whether the branch has nonzero probability.

The certifier limits the number and width of the columns used to build this map.
If the dimensions exceed these limits or the flip set contains a marked occurrence, the certifier reduces the columns for that flip set as above.

<a name="sec-phase"></a>
### Resolving two logical labels

For $k=1$, when the commutation bits alone do not determine a unique logical label, the certifier checks which labels survive cancellation and, if both survive, their relative phase.
As in the single-label test, the full set of outcomes on the branch must have nonzero probability, and a light correction must exist.
The certifier limits the work of setting up common coordinates and solving for the phase on each flip set.
If either limit rules out the phase test, it uses the [general test](#sec-restoration) instead.
These limits do not exclude faults or branches.

**Work limits.**
The phase test allows up to 512 axes and 8192 measured Paulis at any rank.
For larger circuits it allows up to twice each dimension if the measured columns of **all** axes have rank at most 256 and the reduction fits the budget below.
Each flip set may contain at most 512 active axes, counting repeated occurrences separately.
Exceeding this last limit rules out only that flip set, not the common coordinates.

Let $N$ be the number of axes or 512, whichever is larger.
At rank $r$, the first $r$ independent columns require at most $0,1,\ldots,r-1$ column additions respectively, and each other column requires at most $r$.
Count one visit per column addition and one more per column, for at most $U(N,r)=(r+1)(N-r/2)$ visits.
Charge each visit for the full measured width in Python integer digits, using at least the width of 8192 bits, even for sparse columns.
The budget is $U(512,512)$ visits at that minimum width.
For larger circuits, the certifier checks the charge at the proposed rank before storing each new pivot.
Even if setup stops at that pivot, the work so far fits the previous rank's bound: the rejected column has used only the pivots already stored.
The certifier projects the columns only after setup succeeds and remembers a failed setup until the analysis cache is cleared.

**A common basis for all flip sets.**
For every axis in the circuit combine its measured and logical bits into a column $b_\ell$.
An axis product has zero joint column sum exactly when it preserves the skeleton ray.
Indeed, a zero sum implies this by the [single-label argument](#sec-single-label).
Conversely, a product preserving the skeleton ray also preserves the noiseless output ray, hence acts by outside Z factors and a data stabilizer up to phase.
Thus the column relations are exactly the [relations with signs](#sec-stabilizer-sets) $\chi_B$.
For a column sum $u$, let $A_u$ be a product of the signed axes $\chi_\ell a_\ell$ giving that sum.
The choice of product does not matter on $|s\rangle$ or any of its axis translates: every signed relation acts as the identity there.
So $A_u A_v=A_{u+v}$ on their span, and distinct sums give orthogonal states since they differ in a skeleton stabilizer eigenvalue.

Products with zero measured bits act by I or Z outside the data, so their data parts commute with one another and with the data stabilizers.
On one logical qubit distinct nonidentity Pauli labels anticommute.
Thus two joint sums on the same branch can differ by only one nonzero vector $z$.
We call $z$ **invisible** because it changes the logical label but none of the measured bits.
The ambiguity ensures that such a pair exists.
Reduce all measured columns in fixed order, carrying their logical bits.
Reducing the full outcome $y$ in this basis gives a joint sum $u$ whose measured bits are $y$.
This choice of $u$ is a fixed linear lift of $y$.
The only other candidate is $u+z$.
If the reduction cannot express $y$, the certifier falls back to the general test.

**Restricting the coordinates.**
Let $P$ keep the measured pivot coordinates and both logical bits.
Arrange the pivot rows and the reduced basis columns in increasing order of pivot index.
The resulting matrix is triangular with unit diagonal because each pivot is the first nonzero bit of its column.
Thus the pivot coordinates determine every vector in the measured span, regardless of the order in which the certifier packs them.
Hence $P$ is injective on the joint span, preserving all relations and their signs.
Write $b_\ell,u,z$ below in these restricted coordinates, of width at most $512+2$.
A dual vector $v$ here acts on an original column $b$ by $v^\mathsf{T} P b=(P^\mathsf{T}v)^\mathsf{T} b$.
It therefore pulls back by the **transpose**, not by the lift of measured outcomes.
In particular, a weighted sum of columns with weights $v^\mathsf{T} P b$ is the projection of the corresponding sum with witness $P^\mathsf{T}v$.
Injectivity makes equality of that sum to zero or to the invisible difference equivalent in the two spaces.

**Relative amplitudes.**
Write $\sigma_L=\sum_u c(u) A_u|s\rangle$, extending $c$ by zero outside the span.
Define

$$
H=\sum_{\ell\in L} b_\ell b_\ell^\mathsf{T}\pmod 2,\qquad
s(v)=\sum_{\ell\in L}\chi_\ell [b_\ell\cdot v=1]\pmod 4.
$$

In the binary Fourier transform $\sum_u(-1)^{u\cdot x}c(u)$, each flipped rotation contributes a factor proportional to $1+\mathrm{i}\chi_\ell(-1)^{b_\ell\cdot x}$.
Relative to its value at zero, the transform is therefore $\mathrm{i}^{-s(x)}$.
Expanding the parities gives $s(x+v)=s(x)+s(v)-2x\cdot Hv$ modulo four.
Substituting $x+v$ for $x$ in the inverse transform gives

$$
c(u+Hv)=\mathrm{i}^{s(v)}(-1)^{u\cdot v} c(u).
$$

Solve $Hv=z$ by binary elimination.
If inconsistent, a combination of rows giving a contradiction supplies $v$ with $Hv=0$ and $z\cdot v=1$ by symmetry.
Then $s(v)$ is even since its parity is $v^\mathsf{T}Hv$.
The recurrence allows only $u+t z$ with $t=u\cdot v+s(v)/2\bmod 2$ to have nonzero amplitude.
Since the branch has nonzero probability, this amplitude must be nonzero, so we use its logical label.

Otherwise both terms occur, with ratio $\eta=\mathrm{i}^{s(v)}(-1)^{u\cdot v}$.
Before applying $P_F$ the branch is proportional to $A_u(I+\eta A_z)|\Psi\rangle$.
For $\eta=\pm1$ this is an eigenstate of a nontrivial logical Pauli, which no Pauli translate of the noiseless state can be because its Pauli stabilizer group is complete.
No correction passes.
For $\eta=\pm\mathrm{i}$, applying $A_z$ exchanges $(I+\mathrm{i}A_z)|\Psi\rangle$ and $(I-\mathrm{i}A_z)|\Psi\rangle$ up to phase.
On the first such branch, the general test on all four classes finds at most one restoring label.
Remove the logical label of $A_u$ by XOR to obtain the label for that ratio alone; the opposite ratio adds $z$.
If none passes, neither ratio has a Pauli correction.
These two answers apply across flip sets because the signed basis is fixed.
On each branch add back its lift's label and compare with the label of $R$, which already includes $P_F$.

<a name="sec-representatives"></a>
### Reusing the analysis of equivalent flip sets

The search can reuse cached work by choosing a common flip set for different descriptions of a fault.
Let $S$ be a product of signed skeleton stabilizers, so $S|s\rangle=|s\rangle$.
Moving $S$ through the rotations negates the angles at exactly the occurrences in $A(S)$.
Since $W R_L^\dagger$ is $W$ with the angles in $L$ negated,

$$
P_F S W R_{L\oplus A(S)}^\dagger |s\rangle
= P_F W R_L^\dagger S |s\rangle
= P_F W R_L^\dagger |s\rangle.
$$

Thus we may replace $L$ by $L\oplus A(S)$ **provided we also replace** $P_F$ by $P_F S$ up to phase.
This adds the commutation bits of $S$ to both the measured and the logical bits.
The proxy outcomes $y$ and the measured bits $f$ can shift together, but the physical outcomes $f\oplus y$, their probabilities, and the projected states are unchanged.
Hence the acceptance probability, branch count, syndrome sectors, and residual weights are unchanged, as are the analysis limits that depend on these quantities.

Row-reduce the sets $A(S_i)$ as binary vectors, carrying the two groups of commutation bits through the same row operations.
Each reduced row describes a product of skeleton stabilizers.
Adding the rows whose pivots are set in $L$ clears those pivots, since each row vanishes at the other pivots.
The result is the unique pivot-free flip set in the coset of $L$ modulo the row space: every nonzero vector in that space has a pivot bit set.
This reduction is linear, so we may reduce each circuit error once and add its representative to those of the other errors in a fault.
It need not decrease the number of flipped T gates.
The search uses these representatives to analyze faults, [test for acceptance](#sec-closing), and [rule out faults using lighter ones](#sec-search-rank).
It does not use them to group classes or choose channels for a counterexample.

A fault passes the residual weight test if it is rejected or if every sector it reaches has residual weight at most the fault weight $w$.
After checking that the classes admit distinct channels, the search can reuse a pass if the sums of the representatives agree in all three fields: flip set, measured bits, and logical bits.
Within one search these sums determine acceptance and every sector's residual weight.
Since the search checks weights in increasing order, a residual weight at most $w$ is also at most any later fault weight.
The search caches passes and the analyses of violating faults in a bounded table.
At the first weight with a violation, other class sets with the same representative sum can reuse its analysis.
The search reports each such class set in listing order with its own realization on distinct channels and counts it separately toward the report limit.

<a name="sec-lightest"></a>
## Restrictions on a lightest violation

Suppose $F$ is a lightest accepted fault whose residual weight exceeds its fault weight $w\le w_{\max}$.
We show which restrictions can be imposed without losing **any** such $F$.

<a name="sec-classes"></a>
### Interchangeable errors

`CircuitErrorPropagationTable.get_merged_circuit_errors` groups errors with equal propagation rows and equal signatures into **classes**.
The rows record commutations with all axes, detectors, observables, and skeleton stabilizers.
A signature discards the bits of earlier rotations, whereas an [output signature](#sec-output-signatures) keeps those bits and the skeleton stabilizer bits only.
Equal propagation rows and signatures imply equal flip sets and equal output signatures.
The product of the two skeleton Paulis stabilizes $|s\rangle$ up to phase and commutes with $W$, so it also stabilizes $|\Psi\rangle$ up to phase.
Its restriction to the data is therefore a stabilizer up to phase, and it has only I or Z outside.
Thus class members have the same measured and logical bits as well as the same flip set.

Removing an error of zero [output signature](#sec-output-signatures), or two members of one class, preserves the output state up to phase.
It also preserves distinctness of channels among the remaining errors.
This would give a lighter violation, or make the noiseless state violate the bound, both impossible.
Hence $F$ uses distinct classes of nonzero output signature.

<a name="sec-zero-subsets"></a>
### Subsets with zero extended flags

The **extended flags** of a class are $\varepsilon=(L,\pi(f))$.
Suppose a nonempty proper subset $G$ of $F$ has extended flags summing to zero, and write $H=F\setminus G$.
Let their weights be $g$ and $h$.
Both are realizable by restriction to their original channels.

Since $G$ flips no rotation, it acts as a Pauli after the noiseless circuit.
It preserves the selected detector parities, so it is accepted and its removal leaves $H$ accepted.
The data part $Q$ of that Pauli takes the span of accepted data states of $H$ onto that of $F$: the outside part only permutes and rephases the outside outcomes.
By minimality, $Q|\psi\rangle\in V_g$ and the accepted data states of $H$ lie in $V_h$.
For every Pauli $E$ of weight at most $h$,

$$
Q E|\psi\rangle=\pm E Q|\psi\rangle\in V_{g+h},
$$

since Pauli weight is subadditive in either metric.
Thus $Q V_h\subseteq V_{g+h}$, contradicting the violation.
Mere acceptance of a subset does not supply this Pauli action.

For the matrix of the $w$ extended flag columns, the only allowed nonzero kernel vector is the all-ones vector.
Equivalently, the rank is $w$, or it is $w-1$ and the total is zero.
In the [Clifford search](../../../circuits/certification/fault_propagation.md#sec-irreducible-faults), acceptance itself requires zero total flags.
Here a lightest violation can have independent columns.
In the [readout example](#sec-example) the Z error has a nonempty flip set, while the readout error has no flips and toggles the detector.

<a name="sec-listing"></a>
## Listing candidates exactly once

A **candidate** is an accepted set of distinct classes with nonzero output signatures that passes the extended-flag rank test and admits a realization on distinct channels.
These conditions are necessary for a lightest violation, but the residual test still decides whether a candidate violates the bound.

<a name="sec-remainders"></a>
### Remainders modulo the detector span

Let $\Gamma$ be the span of the selected detector columns $\pi(g_\ell)$ over all rotation occurrences.
Every point in $C_L$ lies in $\Gamma$: a parity orthogonal to all these columns has $B=\varnothing$ in the [parity formula](#sec-branches), so its outcome is zero.
Reduce each class's detector bits modulo $\Gamma$ using a fixed reduced basis, and call the remainder $\rho$.
This map is linear, so every accepted fault has total remainder zero.
The converse fails: $C_L$ depends on $L$ and on signs.
Nor does zero remainder of a subset imply [zero extended flags](#sec-zero-subsets).

<a name="sec-bin-joins"></a>
### Joining bins

Group classes into **bins** by $(\rho,L)$ and, within a bin, into **values** by equal selected detector bits.
Order bins by number of values, breaking ties by first class, and order values by first class.
This puts a bin with the most values last, where a lookup can replace a loop over its values.
List nondecreasing sequences of $w$ bin indices, allowing repetitions.

The **half table** stores suffixes of length $\max(1,\lfloor w/2\rfloor)$ by the sum of their remainders.
Stream the remaining prefixes in lexicographic order and retrieve matching suffixes in lexicographic order for each prefix.
Match equal sums, requiring the first suffix index to be **at least** the last prefix index when the prefix is nonempty.
Each sequence summing to zero has exactly one such split.
At weight one the prefix is empty; at odd weights above one the shorter half is stored.

Above weight four, the search first tries [matching by set bits](../../../circuits/certification/fault_propagation.md#sec-sparse-matching) if it can store one capacity per bin.
The keys are the remainders, and each bin's capacity is its number of values: another occurrence would force a [repeated value](#sec-closing).
Distinct bins with the same key remain distinct choices.
The matcher continues even from a zero partial sum, since a subset with zero remainder need not have zero extended flags.
It returns the matching bin sequences in lexicographic order, not a decision about acceptance.

If the half table would not fit, the matcher may sort matches in several blocks, keeping all matches with the same first bin together.
If matching cannot finish within its limits, the search discards any partial matches and uses the half table if it fits.
Otherwise it raises `FaultEnumerationLimitError` before returning any rows of that weight.

<a name="sec-three-bins"></a>
### Joining three bins by a shared bit

At weight three the ordinary join looks up a third bin for every nondecreasing pair of bins.
When the remainders are sparse, an index of the bins containing each bit can avoid many of these lookups.
Both routes use the same table of single bins, sorted by remainder and then by bin index.

Fix the smallest bin index $i$ and consider the suffix of indices starting at $i$, including $i$ itself.
If $\rho_i$ is nonzero, choose a set bit of $\rho_i$ that occurs in as few remainders in the suffix as possible.
Exactly one of the other two remainders must contain that bit for the three to sum to zero.
For each such bin $j$, look up all bins $k \ge i$ of remainder $\rho_i \oplus \rho_j$.
Requiring $k \ge j$ would miss triples where $j$ comes last.
The chosen bit distinguishes the two partners, so each triple occurs once, even when $i$ repeats.
Sort each pair of partners and then the pairs for this $i$ to recover lexicographic order.

A reverse scan counts the occurrences of each bit in the suffix.
If the chosen bit occurs $d$ times, the last $d$ entries in its index list are exactly the eligible bins because that list is increasing.
For a suffix of size $s$ with largest remainder multiplicity $m$, each lookup returns at most $\min(s-d,m)$ partners: they lack the chosen bit and have one specified remainder.
Thus $d\min(s-d,m)$ pairs suffice for this first bin.

If $\rho_i=0$, pair each bin in the suffix with itself and every later bin with the same remainder.
A key occurring $c$ times contributes exactly $c(c+1)/2$ pairs.
In the reverse scan, adding a bin increases this total by one plus its number of equal-key successors.
The sorted table supplies those counts and the links to the next equal key.

The ordinary half-table limit applies before choosing a route.
Before emitting triples, the search checks space for the table, batch, index and construction arrays, and the largest pair buffer with sorting scratch.
It estimates work from the scans of the packed words and set bits, the index size, the lookups or equal-key traversals, and the pair bounds.
If the extra storage does not fit or the estimate exceeds half the ordinary pair count, the search falls back to the ordinary join rather than raising an error.
This estimate is a heuristic, not a bound on running time.

<a name="sec-four-bins"></a>
### A second route at weight four

If the half table is too large at weight four, the search splits the zero sums of four remainders into two disjoint cases.
Either all four remainders are distinct or they cancel in equal pairs: once two agree, the other two must agree.
For distinct remainders use the [four-key pair matcher](../../../circuits/certification/fault_propagation.md#sec-pair-join), comparing the remainders' pair sums, not just their hashes.
Expand each match into every choice of one bin for each of its four keys.

For equal pairs, fix the first bin and pair it with a bin of the same remainder.
If the two pair remainders differ this determines the pairing uniquely.
If all four agree, pair the first bin with the second in sorted order to avoid counting the other pairings.
Skip any sequence in which a bin, counted across both pairs, occurs more often than it has values: this would force a [repeated value](#sec-closing).
Sorting the remaining three indices for each first bin and emitting their triples in lexicographic order recovers the half-table order after these exclusions.
Neither route decides acceptance.

<a name="sec-closing"></a>
### Exact acceptance and distinct channels

The bins fix the total flip set $L$.
For each choice of the first $w-1$ values, the last value must have selected detector bits equal to the sum of the preceding bits plus $o_L$, modulo $B_L$.
This follows directly from $\pi(f)\in o_L+B_L$.
All choices in the last bin already give the required total remainder, so the test can use coordinates in $\Gamma$ alone.
Indexing the last bin by these reduced coordinates finds exactly the values that close the sequence.

Compute $C_L$ directly in the pivot coordinates of the reduced basis of $\Gamma$, in increasing detector order.
Each parity on these coordinates extends by zeros on the other detectors, so the [signed parity formula](#sec-branches) gives the projected support, including its offset.
These coordinates determine every point of $C_L$ because [the entire coset lies in $\Gamma$](#sec-remainders).
Write any nonzero vector in $\Gamma$ as a sum of basis rows.
The least pivot among those rows survives in the sum because no other row has that bit set.
It is the lowest set bit of the sum, so projection preserves the order of the pivots of $B_L$.
The offset reduced modulo $B_L$ is zero at those pivots and remains so after projection.
The [extended-flag rank test](#sec-zero-subsets) still needs all selected detector bits because a proper subset can have nonzero remainder.

Using [representatives](#sec-representatives) lets the search reuse the same coset of accepted detector bits for more acceptance tests.
Clearing the pivots of a flip set adds the same skeleton stabilizer to every class in a bin, so each bin still has a single flip set and each value a single detector shift.
The shift lies in $\Gamma$: every detector product with parity in $\Gamma^\perp$ commutes with all the rotations and stabilizes the noiseless state.
It therefore stabilizes the skeleton state and commutes with the added stabilizer.
Thus the shift leaves the remainder unchanged, so the join produces the same bin sequences.
The search tests only those that survive [pair exclusions](#sec-search-rank) for acceptance.
Compute the coset from the representative flip sets.
Use the shifted detector coordinates for both the first $w-1$ values and the last bin's index.
This tests the same physical acceptance because the proxy outcomes and detector bits shift together.
Keep the original bins, values, and their order even when their representatives agree.

Within each repeated bin take values in increasing order.
At $w\ge3$ two classes with the same value would form a proper subset whose extended flags sum to zero.
At $w=2$ the pair is the entire fault, so equal values must be allowed, using two distinct classes in increasing order.
At every weight above one exclude classes with zero extended flags, since such a class alone would form a proper subset with zero sum.
At weight one keep them: $C_\varnothing=\lbrace 0\rbrace$.
To list every candidate, apply the rank test to the original extended flags, even when using representatives for acceptance.
Expand each surviving choice into its classes.
Sorting by bin, then value, then class gives every eligible class set exactly one sequence.

Finally require a matching from the $w$ classes to distinct channels containing their members.
By Hall's theorem this is possible exactly when each subset of classes has at least as many available channels as classes.
Keeping only the first $w$ distinct channels per class preserves that test: a subset containing a truncated class still has at least $w$ channels, and every other subset keeps all its channels.
The search can [analyze representatives](#sec-representatives) of the first members of the classes even if their channels collide, but the reported errors must come from an actual matching.

<a name="sec-search-rank"></a>
### Ruling out candidates using lighter faults

Only the increasing-weight search can discard candidates on the strength of lighter faults.
It keeps the original bins, value order, channel choices, and weight bound, and applies the same limits to the original [bin joins](#sec-bin-joins).

**Shortening pairs.**
Let the label of a class be its complete [representative](#sec-representatives): reduced flip set, all shifted measured bits, and logical bits.
The retained classes are all those with [nonzero output signature](#sec-classes).
They include classes rejected as singles and classes absent from the bins above weight one.
Two classes shorten if their labels sum to zero or to the label of any retained class.
First require that every two distinct retained classes with a common channel shorten.
If any fail this test, the search does not shorten pairs.

After joining bins but before testing acceptance, the search can discard a sequence containing two bins if **every** choice of distinct classes from them shortens.
This includes two occurrences of one bin.
To find such pairs, let $x$ be the label of the first class of a bin.
If $x$ has any indexed set bits, choose one of the least frequent as the **pivot**.
If $y$ labels the first class of a partner bin and $z=x\oplus y$ is a replacement label or zero, exactly one of $y$ and $z$ has that bit.
For each label with the bit, look up its sum with $x$ and try both the label and the sum as $y$.
For each partner found, check every class pair using the full labels.
The search needs only a subset of the exclusions: hash collisions can lose matches, but every retained match compares the full labels and the lookup checks both bin indices.

All bin pairs share one table with 32 times as many slots as bins.
The two 16-bit indices in an entry limit the number of bins, not the number of classes.
Before packing, the search budgets 32 MiB for the packed rows, hashing workspace, and bit offsets together, and bounds the total number of set bits separately.
The shared hash cache can retain tables even if the common-channel test fails.
The search therefore packs at most 128 words per label, limiting each table it requests to 2 MiB.

If packing exceeds any of these limits, the search can instead look up sums in a set that shares the original triples.
The same 32 MiB limit then covers one remainder key per bin and the integer digits of two simultaneous sums.
A pivot sum can remain live while the search forms the next sum or checks a class pair.
For each sum, the search rounds the maximum bit length of each field up to whole Python integer digits, at least one per field, and charges their size in bytes.
This limit counts width-dependent payload, not object headers, container overhead, or total memory.

The alternative search tries bins with equal remainders first, since the two remainders cancel and can close a weight-two join.
For other pairs it samples only selected detector bits, retiring dense columns as it builds the index.
Limiting both the number of columns and the length of each list bounds the number of stored incidences even for dense labels.
These choices affect discovery only: both the common-channel test and each bin-pair test still use all three fields.

During construction, each lookup of a sum costs one unit against the lookup limit and the full label width in 64-bit words against the work limit.
The width is the sum of the three maximum field widths in bits, rounded up to whole words, with a minimum of one word.
The alternative charges at the same rate for each class added to the target set, each bin added to the partner index, and each attempted bin pair, even when its slot is occupied.
For each pivot match it reserves three lookups: one to test the sum and two to find partner bins for the two possible roles.
If storage does not fit or the common-channel test cannot finish, the search probes without the index.
If work runs out later, the search uses only fully checked bin pairs.
Checking a joined sequence against the finished table compares only bin indices and does not spend the construction budget.
None of these budgets changes which joins the search admits.

**Reducing the rank test.**
Above weight one, the search applies the rank test to the [representatives](#sec-representatives) **instead of** the original columns.
The **reduced extended flags** in each column consist of the reduced flip set and **all** the shifted selected detector bits.
Keeping only the detector bits at the pivots of the [basis of $\Gamma$](#sec-remainders) would not suffice: a proper subset can have nonzero remainder even though the whole fault has zero remainder.
For example, without rotations $\Gamma$ is trivial, but two errors that flip the same detector can together pass selection and violate the bound.

For each set pivot bit of the original flip set, the reduction adds a fixed row to the flip set and a fixed shift to the detector bits.
The reduction is therefore linear over $\mathbb F_2$.
Every original zero sum stays zero, so the test can only remove candidates.

**Why both exclusions are safe.**
Suppose the search reaches weight $w$.
Induct on weight for all accepted realizations of retained classes, including those that are not original candidates.
At each lighter weight the bound holds and neither analysis limit applies: the search checked the survivors, and the induction covers the omissions.
Neither exclusion skips singles.
A zero total label gives the ideal analysis, with acceptance one, one branch, and residual weight zero.

If the search discards a sequence because of an indexed pair, the common-channel test passed and the two chosen classes shorten.
Delete both errors if their labels sum to zero.
Otherwise replace them by one error of a retained class with that sum.
Cancel repeated classes, and whenever two remaining errors use the same channel, shorten that pair using the common-channel test.
Each step strictly decreases weight and preserves the complete sum, so this ends with a lighter realization on distinct channels or the empty fault.
The lighter bound therefore suffices, and the analysis has the same acceptance probability and branch count.

Otherwise, if a nonempty proper subset $G$ has zero reduced extended flags, restrict the realization to $G$ and its complement $H$.
This covers both a failed original rank test and a zero subset detected only after reduction.
In the representative description, $G$ acts as a Pauli after the rotations and preserves selection.
Thus $G$ is accepted, and $H$ is accepted because it has the same reduced extended flags as the whole fault.
Both parts satisfy their lighter bounds, so the [Pauli argument](#sec-zero-subsets) bounds the original residual weight by $|G|+|H|=w$ in either metric.
The shared reduced extended flags determine the [acceptance probability and number of accepted branches](#sec-branches), though not the residual weight.
Thus a positive probability rounding to zero or a branch count exceeding the limit would already have prevented the search from passing the lighter weight of $H$.
A cached pass also requires agreement in all three representative fields.

The surviving candidates retain their order, so the search reports the same violations up to any cap.
Filling a chunk can require looking farther into the current weight, but the search does not analyze past the cap or change the limits on joining bins.

<a name="sec-positive-search"></a>
## Proving the bound without listing physical faults

When many classes share the same extended flags, the certifier can check a whole group for acceptance before it considers any choices of classes.
The sufficient test in `_positive_search` need not find a physical realization: it checks **more** products than the channels may allow.
It can establish the full bound but cannot report a violation.
On any inconclusive result, including a work or storage limit of this test, the ordered search starts at weight one.

Group the [retained classes](#sec-classes) by the extended flags of their [representatives](#sec-representatives).
The [zero-subset argument](#sec-zero-subsets) applies to these flags too, since replacement preserves the state of every subset up to phase.
Check singletons including zero flags, then pairs of distinct classes with identical nonzero flags.
All other lightest violations must use distinct, nonzero flag values: a repeated value would give a proper zero pair.
Within each selected value keep every class, even when two classes have the same syndrome and logical bits.
The test never infers that a choice has distinct channels.
If a product fails the residual test, even when it has no physical realization, the shortcut declines and the ordered search checks the original classes.

The scalar search sorts distinct values by decreasing [remainder](#sec-remainders).
Traverse increasing index sequences at each weight, requiring the final remainder to equal the sum so far.
If the highest outstanding bit exceeds the highest bit of the next remainder, no suffix starting there or later can cancel it.
Likewise a leading value whose highest bit occurs nowhere else cannot participate, and this removal can be repeated.
The ordering also covers repeated remainders, zero remainders, and products with zero total extended flags.

For a fixed prefix, every choice in a run of equal penultimate remainders requires the same final remainder.
Count one visit per penultimate choice that leaves room for a final index, stopping after the first choice that is too narrow.
For each choice that passes this width test, count every index with the required remainder, but emit an index sequence only for a strictly later index.
If there is no such later index, advancing within the run can only shrink the available suffix.
The search can therefore charge the rest of the run together, including all earlier matches each time.
Otherwise it yields one index sequence at a time so that work on that sequence precedes the next visit.

The shortcut limits the number of circuit errors, the combined width of the flip set and measured bits, the requested weight, and the number of search visits.
These limits do not change the ordered search or its own limits.

<a name="sec-indexed-words"></a>
### Indexed extended-flag choices through five faults

For a bound of four or five, count the distinct nonzero extended flags with zero remainder.
Each subset of the requested size costs a scalar visit even if pair shortening later excludes it.
If the number of such subsets exceeds the scalar visit limit, the shortcut uses `_positive_join` instead.
This rule preserves every case in which the scalar proof could finish.

The generator finds supported choices of extended flags, not certificates or physical witnesses.
It handles singletons and repeated values as [above](#sec-positive-search).
For distinct nonzero values, group them into bins by both [detector remainder](#sec-remainders) and rotation flips.
Distinct values in one bin cancel each other's remainders and flips but have different selected detector bits, so their pair alone cannot pass selection.
Only choices of three or more values need the within-bin pair index.

Choose the bins that occur an odd number of times.
Their remainders must sum to zero, and their flips determine one [signed response](#sec-joint-response) for all choices in these bins and all added pairs.
To find the bins, keep the sum of the remainders chosen so far.
If the sum is nonzero, the remaining bins must include one carrying its lowest set bit.
Try each such bin, or every unused bin at a zero sum.
After choosing a bin, exclude earlier alternatives from that step, not all earlier bins.
Each completion then has just one path: at each step it must take its earliest eligible member.
For the last bin, look up the full required remainder and consider every bin with that key.

Take the earliest selected value in each odd bin, then pair the remaining values consecutively within their bins.
There are at most two pairs.
Order the pairs by their first indices and require both endpoints to follow all earlier choices in their own bin.
The unpaired value must precede pairs in its own bin, but not pairs in other bins.
This recovers exactly the decomposition above, even if the indices from different bins interleave.

Reserve the last pair for closing, or one value in the largest bin when there are no pairs.
The other choices form the opening.
Index every possible closing choice by the sum of its selected detector bits, keeping all ties.
Either scan those keys and test the combined bits against the signed response, or enumerate the response's detector outcomes from its offset and directions and look up the required keys.
The two searches solve the same equation: the opening bits plus the closing bits must equal a supported outcome.
The lifted point still needs a [restoring logical label](#sec-joint-response) and a proof of the residual bound for every class product.
Unlike the wide scalar search, the indexed search does not exclude shortenable pairs.

Call a sequence of selected extended flag values a *word*.
Each position offers one alternative per class with that value.
For a requested bound of five, the indexed search can prove all class products of a supported word together.
This proof requires both a zero data syndrome from the proxy outcome and a zero **calibrated** restoring logical label.

The *comparison label* of a class consists of just the data syndrome and logical commutation bits of its representative.
Unlike the [complete class label](#sec-search-rank), it omits the rotation flips, detector bits, and outside outcomes.
With both shifts zero, XORing the comparison labels of the chosen classes gives the required syndrome and logical commutations.
Check the comparison label of every alternative at every position, including ties, against the labels of the identity and of $X$, $Z$, and $Y$ on each data qubit.
Use the original stabilizer and logical operators, so the label of $Y$ is the XOR of those of $X$ and $Z$ on the **same** qubit.
If every alternative matches, multiply the matching Paulis for any choice of classes.
Their product has the required label and acts on at most as many sites as the word has positions, which bounds both physical and CSS weight.
This proves an [upper bound](#sec-residual), not a minimum or a physical fault realization.
If the proxy contributes a nonzero data syndrome, the calibrated restoring label is nonzero, or any alternative lacks a match, check the whole word by individual corrections.

The search shares the correction cache's space with the single-site Pauli labels, allowing one slot per Pauli before removing duplicates.
For this setup, the slots must fit and the number of data sites must not exceed either the number of distinct extended flag values or the number of remaining visits.
It charges one budget for building indexes, visiting candidates, and checking class products.
One product visit allows up to five label comparisons, charged against the individual checks if the group test fails.
For distinct values, the sum of their class counts is at most five times their product.
For a repeated value with $m\ge 2$ classes, the two positions require $2m\le 5\binom{m}{2}$ comparisons.
Thus a complete proof never needs more visits for a word than checking its products individually.
Visits count search work, not the operations inside a signed response or correction.

In addition to the workspace for forming the representatives, the indexed search estimates up to 4 GiB for its indexes, caches, and scratch space.
It allows for compiling a response and calibrating the signed frame while the indexes are live.
The remaining space limits the total number of values, bin keys, bit postings, and pairs indexed, allowing for a full detector key and Python containers per entry.
This estimate is not a process memory limit.
If either budget runs out or any check fails, the ordered search starts at weight one.

<a name="sec-wide-scalar"></a>
### Workspace checks and wide scalar searches

Above $2^{16}$ circuit errors or $2^{12}$ rotation and measured bits combined, the scalar and indexed searches first check two workspace estimates.
One covers merging circuit errors into classes, and the other covers grouping representatives, assuming up to one class per circuit error.
The larger estimate must fit in 2 GiB, excluding the existing analyzer.
This is not a process memory limit.
The large route also limits circuit errors to $2^{18}$, rotations to 1024, and qubits, propagation columns, and measured bits to $2^{14}$ each.
The response cache holds fewer entries as the rows widen.
The scalar search uses the same signed test, requested weight limit, and search budget in both regimes.

For bounds above one, `_fault_domain` tries the [pair shortening argument](#sec-search-rank) on the large scalar route.
Use complete representative labels, including outside outcomes and both logical bits.
Check every shared channel using all circuit errors of each retained class, not just its first member.
If closure fails, search without pair exclusions.
Otherwise, after all smaller weights pass, skip a sequence if it contains a pair of extended flags for which every class pairing shortens.
A pairing shortens if its labels sum to zero or to a retained label.
The resulting shorter product has a physical realization or is empty by the common-channel argument.

For distinct flags, pair each class of the first flag with every class of the second.
For equal flags, it suffices to check each unordered pair of distinct classes once: a label sums with itself to zero, and reversing a pair preserves its sum.
The search budget pays for scanning circuit errors and representatives, comparing labels on shared channels, and testing these pairings.
Before testing two flags with $a$ and $b$ classes, reserve $ab$ visits even if the flags are equal or the first comparison rules out shortening through that pair.
Another pair in the same sequence can still justify skipping it.
Exhaustion declines the entire proof, so the ordered search still starts at weight one.

<a name="sec-joint-response"></a>
### Signed joint support

The shortcut in `_signed_response` requires at most one logical qubit.
It reduces the full measured columns using selected detector pivots, retaining the outside records and stabilizer outcomes.
If any column reduces to a nonzero vector with no detector bits, the test declines.
Otherwise projection to the selected detectors is injective on the measured span.
Each accepted fault then has one measured branch, since its [branch directions](#sec-branches) belong to this span.
The rank of the span bounds every detector rank, so checking that the corresponding inverse power of two is representable suffices for all acceptance probabilities.

Use the joint columns, signed counts, and polar matrix $H$ of the [phase recurrence](#sec-phase), without projecting away any measured bits.
For a stabilizer state the same argument holds with no logical bits: an axis product with zero measured bits is a stabilizer up to phase.

Within one flip set, sum the auxiliary signs $\chi_\ell$ of occurrences with identical measured and logical bits.
Since each $\chi_\ell$ is odd, a column $b$ contributes $bb^\mathsf{T}$ to $H$ exactly when its sum is odd.
The phase exponent $s(v)$ instead needs the sum modulo four: when $b\cdot v=1$, two equal signs contribute two, whereas opposite signs cancel.
Grouping costs a dictionary lookup and update per flipped occurrence, even when all columns are distinct.
Discard zero columns and columns whose counts vanish modulo four: their rotations contribute only a common phase.
Keep columns with count two even though they contribute nothing to $H$.

Each kernel vector $v$ of $H$ forces $u\cdot v=s(v)/2\bmod 2$ at every supported joint point $u$.
These equations suffice: a point exists by normalization, and the recurrence preserves nonzero amplitude under every shift in $\operatorname{im}H=(\ker H)^\perp$.

Every supported point lies in the span of the retained columns, since each term of the rotation product adds a subset of them.
Build a triangular basis of this span, taking the lowest set bit of each reduced column as its pivot.
Projection onto these pivot coordinates is injective on the span.
It also preserves the rank of $H$, whose columns all lie in the span.
Thus the rows of $H$ at the pivots span its row space.

Start with zero offset.
Process the pivot rows in increasing pivot order.
Each dependent row gives a kernel vector supported on its own pivot and earlier pivots.
If the offset fails the corresponding equation, add the full basis vector at that pivot.
This toggles the required bit without changing earlier ones and keeps the offset in the span.
For a span of dimension $r$, this gives $r-\operatorname{rank} H$ independent equations there.
Their solutions are exactly the supported coset: they include it and have the same dimension.

With detector bits first, each pivot direction either changes the selected outcomes or changes only the logical bits.
There is at most one independent direction of the second kind, by the [invisible-label argument](#sec-phase).
XOR the sum of the representatives’ selected detector bits with the detector bits of the offset and reduce this difference against the first kind of direction.
A nonzero remainder rejects the product; otherwise adding the directions used in the reduction to the offset gives a supported joint point.
If the invisible direction exists, its preimage from elimination gives the phase ratio by the recurrence.
Use the same two-ratio calibration as in the phase test.
Otherwise the point already gives the unique restoring label.

For each class product, XOR the data-stabilizer bits of the proxy outcome with those of the chosen [representatives](#sec-representatives) to obtain the required syndrome.
XOR the restoring label with the representatives’ logical bits to obtain the label the correction must match.
Check the [residual weight](#sec-residual) in the analyzer's original metric.
An obstruction or a residual weight above the fault weight ends the shortcut without making any claim about physical faults.

<a name="sec-certificate"></a>
## What the certificate establishes

Unless the [sufficient test](#sec-positive-search) proves the full bound, the search checks increasing fault weights up to $w_{\max}$, stopping at the first weight with a violation.
It need not list weights above the number of available channels or above one plus the rank of all extended flag columns, by the [kernel argument](#sec-zero-subsets).
Every lightest violation is a candidate and every reported violation has a realization, so the first failing weight is exact.

On success `checked_weight` is $w_{\max}$.
On failure it is the first failing weight $w$; all lighter weights passed.
With `max_counterexamples=None`, the search exhausts that weight, reporting one realization per violating class set, not every physical realization.
Reaching a finite report cap stops the analysis and sets `complete=False`, even if the last report happened to be the last violation.
No heavier weight is then checked.
If a limit rules out a shortcut, the certifier falls back to the general method.
If a limit prevents it from completing fault analysis or candidate enumeration, it raises an exception rather than issuing a partial certificate.

In the [readout example](#sec-example), `max_weight=2` suffices to prove a violation: `SyndromeSector.residual_weight` is `None`, meaning **above two**, so the counterexample's `residual_weight_lower_bound` is three.
With `max_weight=3` the same sector has exact weight three, still from a pair of errors.
In either case the printed counterexample identifies an original Z error inside the repeat and the original readout, not the fresh ancilla qubit used to hold its record.
