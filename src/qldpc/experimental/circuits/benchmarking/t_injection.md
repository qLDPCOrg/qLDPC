# Exact forward T injection

`evaluate_t_injection` measures how well a physical resource implements a logical T gate when the data controls the transversal CX.
A preparation fault can pass every selected detector and still combine with a later fault to cause a logical error.
The calculation therefore uses the accepted resource without first correcting it.

To test the gate, prepare the encoded data and a reference in a logical Bell pair.
Compare their state after injection with the state that an ideal T gate on the data would produce.

In this synthetic CSS $[[3,1,1]]$ example, sites 0 and 1 form a separate spectator Bell pair and site 2 carries the logical qubit.
The last output wire, not the last wire of the circuit, carries the logical state.

```python
from fractions import Fraction

import stim

from qldpc import codes
from qldpc.experimental.circuits.benchmarking import evaluate_t_injection

code = codes.CSSCode([[1, 1, 0]], [[1, 1, 0]])
prep = stim.Circuit("""
    H 4 0
    CX 4 1
    S[T] 0
    Z_ERROR(0.125) 0
""")
result = evaluate_t_injection(
    prep, code, output_qubits=(4, 1, 0), post_select=True, use_error_probability=0
)
assert result["acceptance"] == 1
assert result["conditional_entanglement_infidelity"] == Fraction(1, 8)
```

After injection, the Z fault negates the relative amplitude of $|11\rangle$ with respect to $|00\rangle$ in the data and reference, making their state orthogonal to the target.
The loss averages over accepted runs, including all fault orders, and is not a fault-tolerance certificate.

<a name="sec-effect"></a>
## Physical Bell effect

Let $H$ contain independent rows spanning the common X and Z checks.
Self-orthogonality makes every row even, and encoding one qubit makes the length odd.
Thus the all-sites mask $\ell$ commutes with the checks and gives anticommuting logical operators $X_L=X(\ell)$ and $Z_L=Z(\ell)$.
Use $Y_L=iX_LZ_L$, including its sign.
The ideal preparation must have expectation one for every check and $1/\sqrt{2}$ for both logical X and Y.
These conditions put the reduced state in the code space and fix its entire logical Bloch vector.

Let $\sigma$ be the unnormalized resource on runs matching the selected ideal detector parities, and $A=\operatorname{Tr}\sigma$.
Write $\pi$ for mask parity and $f(s)$ for the parity of the minimum-weight correction at syndrome $s$, breaking ties by smallest integer mask with bit zero first.
All bit sums below are XOR.
The data controls the transversal CX and survives, while the resource is the target and is measured destructively in Z.
For bookkeeping, commute incoming data errors through the CX and combine them with the operation errors.
The pre-error XOR word $w$ is the target word just after the ideal CX on the clean Bell input and the actual accepted resource, before these combined errors.
For resource X- and Z-check syndromes $s,t$, respectively, $Hw=t$ because the clean data word has zero syndrome.
The reported word $y$ determines the decoded decision $d=\pi(y)+f(Hy)$.

Let $x,z$ be the combined X and Z error masks on the surviving data, and let $r$ include both the combined X errors on the measured resource and the readout flips, so $y=w+r$.
An incoming Pauli $X(h)Z(g)$ contributes $h$ to both $x$ and $r$, and $g$ to $z$, not to $w$.
Define the survivor displacement $a$, phase bit $q$, and decision offset $b=d+\pi(w)$ by

$$
a=\pi(x)+f(Hx),\qquad
q=\pi(z)+f(s+Hz),\qquad
b=\pi(r)+f(t+Hr).
$$

The destructive word distinguishes different $t$, and the terminal X syndrome distinguishes different $s$ for fixed errors.
Consequently only the diagonal syndrome blocks of $\sigma$ contribute, but the logical coherences within each block matter.
The survivor's decoded displacement $a=1$ gives zero Bell overlap.
For $a=0$, the survivor has phase sign $(-1)^q$.

To see the feedforward sign, use logical computational labels given by physical parity within each syndrome sector.
For $\pi(w)=0$ the two Bell amplitudes sample resource labels 0 and 1, and for $\pi(w)=1$ they sample 1 and 0.
The exchange conjugates the coherence.
For $d=1$, virtual S multiplies the decoded logical $|1\rangle$ amplitude by $i$ relative to $|0\rangle$.
It acts in the frame after terminal CSS correction, not on the all-sites parity before correction.
For example, a correctable single X flips physical parity without changing the decoded label.
Projecting onto $(|00\rangle+e^{i\pi/4}|11\rangle)/\sqrt{2}$ and summing both pre-error parities gives the following success mass for a block of trace $m$ and unnormalized logical moments $X,Y$:

$$
\mathbf{1}_{a=0}\left(\frac m2+
\frac{(-1)^q}{2\sqrt{2}}\left[X+(-1)^b Y\right]\right).
$$

For an efficient sum, expand $(-1)^{f(s)}=\sum_u c_u(-1)^{u\cdot s}$ by the Walsh transform and set $L_u=\ell+H^\mathsf{T}u$.
The joint noise character $\Phi(i,j,k)$ is the expectation of $(-1)^{i\cdot x+j\cdot z+k\cdot r}$.
At common operation error probability $p$ it is

$$
\Phi(i,j,k)=(1-16p/15)^{|i\cup j\cup k|}
(1-4p/3)^{|i\cup j|}(1-2p)^{|k|}
\mathbb{E}_{h,g}(-1)^{(i+k)\cdot h+j\cdot g}.
$$

Each touched CX pair contributes once: eight of its fifteen nonidentity Paulis reverse any nontrivial character.
Similarly two of the three nonidentity idle Paulis reverse a nontrivial survivor character.
The expectation over $h,g$ accounts for the propagated incoming errors in $x,z,r$.
Average the sign over mutually exclusive outcomes within each incoming channel before multiplying independent channels.

Write $J(j,k)=[\Phi(0,j,k)+\sum_m c_m\Phi(L_m,j,k)]/2$ to enforce $a=0$.
With $S_P(u)=P(H^\mathsf{T}u)$ and $\langle P\rangle=\operatorname{Tr}(P\sigma)$, the passing Bell success mass is

$$
A F_e=\frac{A J(0,0)}2+\frac{1}{2\sqrt{2}}\left[
\sum_u c_u J(L_u,0)\langle X_L S_X(u)\rangle+
\sum_{u,v}c_uc_v J(L_u,L_v)\langle Y_L S_X(u) S_Z(v)\rangle
\right].
$$

The reported loss is $1-F_e$ only when $A>0$.
No syndrome or readout outcome supplies an additional acceptance condition.

<a name="sec-limits"></a>
## Direct calculation limits

The code may have at most seven sites and 128 checks of each type.
The preparation uses the input limits of `evaluate_preparation` and only the direct signed calculation, with at most 12 selected detectors, 256 deferred wires, and 8192 bits for channel denominators.
All probes together must fit the 64-probe and 500,000-step direct budgets.
The work estimate charges ideal probes as noisy ones and reserves another noisy probe for repeating the ideal detector sign checks.
With $k$ selected detectors this reserves $2^k$ characters for at most $k$ repeated checks.

With $d$ independent checks per type, the ordinary calculation uses $2d+2$ ideal probes, the identity for acceptance, $2^d$ X moments, and $4^d$ Y moments.
At seven sites the noisy probes alone would number 73.
Instead, evaluate all eight Z stabilizers including identity.
If a nonidentity $S_Z(m)$ has expectation $\pm A$, positivity puts the entire accepted state in that eigenspace.
The Y moments at $v$ and $v+m$ therefore agree up to that sign.
Only 32 Y probes are needed, for a total of $8+8+8+32=56$ probes including ideal validation.
If no such stabilizer exists the operation raises `OverflowError`.

The operation probability denominator may have at most 1075 bits, enough for any finite binary64 probability.
Incoming noise is limited to 32 instructions, 32 targets, and 8192 bits summed over the largest outcome denominator bit length in each target group.
Explicit channel probabilities must sum to at most one as stored.
The remaining contraction uses at most 73 values of $J$, each with at most nine noise characters.
These limits do not bound the memory needed to read one Stim instruction.
The operation has no grouped fallback and never substitutes a simulation or a rounded result.
