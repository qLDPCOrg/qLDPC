# SPDX-License-Identifier: Apache-2.0

"""Cayley complexes and chain complexes."""

from __future__ import annotations

import collections
import functools
import itertools
from collections.abc import Collection, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import galois
import networkx as nx
import numpy as np
import numpy.typing as npt

from qldpc.math import resolve_field

from ._symmetries import get_block_permutations

if TYPE_CHECKING:
    from qldpc import abstract


class CayleyComplex:
    """Left-right Cayley complex, used for constructing quantum Tanner codes.

    A Cayley complex is a geometric structure that is built out of two subsets A and B of a group G.
    The subsets respectively act on elements of G from the left and right, and must be symmetric,
    which is to say (for example) that if ``a ∈ A``, then ``a^-1 ∈ A``.  Either subset may be empty,
    but not both.

    The generating data (A,B) is used to build vertices V, edges E, and faces F as follows:

    - vertices are members of a cover of G, which is described below,
    - edges have the form (g, ag) and (g, gb), and
    - faces f(g,a,b) have the form {g, ag, gb, agb}::

         g  →  gb
         ↓     ↓
        ag  → agb

    If the complex is disconnected, we keep only the component connected to the identity element.

    After constructing the complex (V,E,F), we can define two bipartite directed graphs:

    - subgraph_x with edges ( g, f(g,a,b)), and
    - subgraph_z with edges (ag, f(g,a,b)),

    where g ranges over the vertices V_0 that carry X-type checks, as described below.  These
    graphs, which QTCode.get_subgraphs builds, are used to construct classical Tanner codes that
    serve as the X and Z sectors of a quantum CSS code known as a quantum Tanner code.

    If the vertices were the members of G itself, there would be two complications.  First, in order
    for the faces to be nondegenerate (that is, for each face to contain four vertices), the
    generating data (A,B) would have to satisfy the Total No Conjugacy condition:

    [1] ``ag != gb`` for all g,a,b in (G,A,B).

    Second, in order to construct a valid quantum Tanner code out of subgraph_x and subgraph_z, the
    graph (V,E) would have to be bipartite, ``V = V_0 ∪ V_1``, such that (for example) nodes
    {g, agb} are in one partition, while nodes {ag, gb} are in the other partition.  The nodes V_0
    and V_1 would then be used as the source nodes of subgraph_x and subgraph_z.  The graph (V,E) is
    bipartite in this way if, for example:

    [2] Some subgroup of G of index 2 contains no member of A or B.

    Every edge then joins the two cosets of that subgroup, which can serve as V_0 and V_1.

    CayleyComplex therefore builds the complex on a cover of G.  By default (bipartite=False), it
    builds the "quadripartite" complex of https://arxiv.org/abs/2206.07571, whose cover satisfies
    [1] and [2] for any A and B.  Its vertices are members of the quadruple cover ``G × Z_2 × Z_2``,
    where ``Z_2 ~ {0,1}`` is the 2-element group (under addition), and the members of A and B act as

    - ``a --> (a,1,0)``, and
    - ``b --> (b,0,1)``,

    such that ``(a,1,0) * (g,s,t) = (ag,s+1,t)`` and ``(g,s,t) * (b,0,1) = (gb,s,t+1)``.  The
    corners of each face then lie in four different classes (s,t) of vertices.  The members (g,s,t)
    of the cover with s = t form a subgroup of index 2 that contains no member (a,1,0) or (b,0,1),
    and V_0 is the set of vertices of classes (0,0) and (1,1).

    If bipartite=True, CayleyComplex builds the "bipartite" complex of
    https://arxiv.org/abs/2202.13641, whose vertices are members of the double cover ``G × Z_2``, on
    which the members of A and B act as

    - ``a --> (a,1)``, and
    - ``b --> (b,1)``,

    such that ``(a,1) * (g,s) = (ag,s+1)`` and ``(g,s) * (b,1) = (gb,s+1)``.  This cover satisfies
    [2], since the members (g,0) of the cover form a subgroup of index 2 that contains no member
    (a,1) or (b,1), and V_0 is the set of vertices of class 0.  It satisfies [1] only if A and B do,
    so CayleyComplex checks that they do.

    References:

    - https://arxiv.org/abs/2202.13641
    - https://arxiv.org/abs/2206.07571
    - https://www.youtube.com/watch?v=orWcstqWGGo
    """

    # generating data
    subset_a: set[abstract.GroupMember]
    subset_b: set[abstract.GroupMember]
    bipartite: bool

    def __init__(
        self,
        subset_a: Iterable[abstract.GroupMember],
        subset_b: Iterable[abstract.GroupMember] | None = None,
        *,
        bipartite: bool = False,
    ) -> None:
        """Construct a left-right Cayley complex.

        Args:
            subset_a: The members of the symmetric subset A, which act from the left.  Repeated
                members are merged.
            subset_b: The members of the symmetric subset B, which act from the right.  Repeated
                members are merged.  By default, B is A.  A = B never satisfies the Total No
                Conjugacy condition, since ``a e = e a`` for the identity e, so this default with
                bipartite=True always raises a ValueError.
            bipartite: Whether to build the bipartite complex, rather than the quadripartite one.

        Raises:
            ValueError: If A and B are both empty, A or B is not symmetric, or bipartite is True and
                A and B do not satisfy the Total No Conjugacy condition.
        """
        # copy the subsets into lists, since an iterator can be read only once
        subset_a = list(subset_a)
        subset_b = subset_a if subset_b is None else list(subset_b)

        # merge repeated members, including members that differ only by trailing fixed points
        subset_a, subset_b = CayleyComplex._resize_members(subset_a, subset_b)
        if not subset_a and not subset_b:
            raise ValueError("A Cayley complex needs at least one generating member")

        # assert that the generating subsets are symmetric
        for subset, name in [(subset_a, "subset_a"), (subset_b, "subset_b")]:
            for member in subset:
                if ~member not in subset:
                    message = (
                        "Provided generating subsets are not symmetric\n"
                        + f"Generating {name} contains {member} but not its inverse, {~member}"
                    )
                    raise ValueError(message)

        # save generating data
        self.subset_a = subset_a
        self.subset_b = subset_b
        self.bipartite = bipartite

        # if asked for a bipartite complex, run a validity check
        if bipartite and not CayleyComplex.satisfies_total_no_conjugacy(subset_a, subset_b):
            raise ValueError("Provided group and subsets do not satisfy Total No Conjugacy")

    @functools.cached_property
    def graph(self) -> nx.Graph:
        """Graph consisting of the nodes and edges of the complex."""
        return CayleyComplex.build_cayley_graph(self.cover_subset_a, self.cover_subset_b)

    @functools.cached_property
    def cover_subset_a(self) -> set[abstract.GroupMember]:
        """Subset induced by taking the double cover(s) of the group for this complex."""
        from qldpc import abstract

        identity, shift = abstract.CyclicGroup(2).generate()
        if not self.bipartite:
            shift = shift @ identity
        return {aa @ shift for aa in self.subset_a}

    @functools.cached_property
    def cover_subset_b(self) -> set[abstract.GroupMember]:
        """Subset induced by taking the double cover(s) of the group for this complex."""
        from qldpc import abstract

        identity, shift = abstract.CyclicGroup(2).generate()
        if not self.bipartite:
            shift = identity @ shift
        return {bb @ shift for bb in self.subset_b}

    @staticmethod
    def build_cayley_graph(
        subset_a: Iterable[abstract.GroupMember],
        subset_b: Iterable[abstract.GroupMember] = (),
    ) -> nx.Graph:
        """Build a left-right Cayley graph generated from the identity element of a group.

        Either subset may be empty, but not both.  Repeated members are merged, including members
        that differ only by trailing fixed points.  The nodes of the graph act on the largest number
        of points of any member.  The graph is built breadth-first from the identity, applying the
        members of each subset in sorted order, so that the order of its nodes and edges is
        reproducible.
        """
        subset_a, subset_b = map(
            sorted, CayleyComplex._resize_members(list(subset_a), list(subset_b))
        )

        # identify the identity element
        member = next(itertools.chain(subset_a, subset_b), None)
        if member is None:
            raise ValueError("A Cayley graph needs at least one generating member")
        identity = member * ~member

        # build the graph breadth-first from the identity
        graph = nx.Graph()
        graph.add_node(identity)
        nodes_to_add = collections.deque([identity])
        while nodes_to_add:
            gg = nodes_to_add.popleft()
            # "L" and "R" for left- and right-acting members
            neighbors = [(aa * gg, "L") for aa in subset_a] + [(gg * bb, "R") for bb in subset_b]
            for neighbor, edge_type in neighbors:
                if neighbor not in graph:
                    nodes_to_add.append(neighbor)
                graph.add_edge(gg, neighbor, type=edge_type)

        return graph

    @staticmethod
    def satisfies_total_no_conjugacy(
        subset_a: Collection[abstract.GroupMember],
        subset_b: Collection[abstract.GroupMember],
    ) -> bool:
        """Check the Total No-Conjugacy condition: ``aa gg != gg bb`` for all gg, aa, bb."""
        from qldpc import abstract

        group = abstract.Group(*subset_a, *subset_b)
        return all(
            aa * gg != gg * bb
            for gg, aa, bb in itertools.product(group.generate(), subset_a, subset_b)
        )

    @staticmethod
    def _resize_members(
        subset_a: Collection[abstract.GroupMember], subset_b: Collection[abstract.GroupMember]
    ) -> tuple[set[abstract.GroupMember], set[abstract.GroupMember]]:
        """Read the members of two subsets on the largest number of points, merging repeats.

        A SymPy permutation acts on the points up to the largest one in its cycles or array form,
        unless given a size, so trailing fixed points can be omitted and one group member can appear
        in different forms.  These forms compare unequal, so they would be different nodes of a
        graph.  Forms on different numbers of points would also make the covers in cover_subset_a/b
        put their extra factors on different points.
        """
        from qldpc import abstract

        size = max((member.size for member in itertools.chain(subset_a, subset_b)), default=0)
        resized_a, resized_b = (
            {abstract.GroupMember(member.array_form, size=size) for member in subset}
            for subset in [subset_a, subset_b]
        )
        return resized_a, resized_b


class ChainComplex:
    """Chain complex: a sequence modules with "boundary operators" that map between them.

    An n-chain complex with modules (A_0, A_1, ..., A_n) can be written as

    ``{} <--[d_0] A_0 <--[d_1] A_1 <-- ... <--[d_n] A_n <--[d_{n+1}] {}``

    Here j is called the "degree" of A_j, and ``d_j : A_j --> A_{j-1}`` is a "boundary operator" or
    "differential".  Neighboring boundary operators annihilate, in the sense that
    ``d_{j-1} d_j = 0``.

    In practice, we represent a chain complex by the boundary operators (d_1, d_2, ..., d_n), which
    are in turn represented by matrices over (i) a finite field, or (ii) a ring, such as a group
    algebra.  The boundary operators d_0 and d_{n+1} are formally treated as ``0 × dim(A_0)`` and
    ``dim(A_n) × 0`` matrices.

    References:

    - https://en.wikipedia.org/wiki/Chain_complex
    - https://arxiv.org/abs/1810.01519
    - https://arxiv.org/abs/2103.06309
    """

    _field: type[galois.FieldArray]
    _ops: tuple[npt.NDArray[np.int_] | abstract.RingArray, ...]

    # if boundary operators are defined over a ring, keep track of the base ring
    _ring: abstract.Ring | None

    def __init__(
        self,
        ops: Sequence[npt.NDArray[np.int_] | abstract.RingArray],
        field: int | type[galois.FieldArray] | None = None,
        *,
        skip_validation: bool = False,
    ) -> None:
        from qldpc import abstract

        # check that either all or none of the operators are defined over a ring
        if not (
            all(isinstance(op, abstract.RingArray) for op in ops)
            or not any(isinstance(op, abstract.RingArray) for op in ops)
        ):
            raise ValueError("Invalid or inconsistent operator types provided for a ChainComplex")

        # identify the base field and/or ring for the boundary operators of this chain complex
        fields = {resolve_field(field)} if field is not None else set()
        rings = set()
        for op in ops:
            if isinstance(op, abstract.RingArray):
                fields.add(op.field)
                rings.add(op.ring)
            elif isinstance(op, galois.FieldArray):
                fields.add(type(op))
        if len(fields) > 1 or len(rings) > 1:
            raise ValueError("Inconsistent base fields or rings provided to a chain complex")
        self._field = fields.pop() if fields else galois.GF2
        self._ring = rings.pop() if rings else None

        # identify the boundary operators of this chain complex
        self._ops = tuple(op.view(self.field) for op in ops) if self._ring is None else tuple(ops)

        if not skip_validation:
            self._validate_ops()

    @property
    def field(self) -> type[galois.FieldArray]:
        """The base field of this chain complex."""
        return self._field

    @property
    def ring(self) -> abstract.Ring | None:
        """The base ring of this chain complex."""
        return self._ring

    @property
    def num_links(self) -> int:
        """The number of "internal" links in this chain complex."""
        return len(self.ops)

    @property
    def ops(self) -> tuple[npt.NDArray[np.int_] | abstract.RingArray, ...]:
        """The boundary operators of this chain complex."""
        return self._ops

    def dim(self, degree: int) -> int:
        """The dimension of the module of the given degree."""
        return self.op(degree).shape[1]

    @property
    def T(self) -> ChainComplex:
        """Transpose and reverse the order of the boundary operators in this chain complex.

        Boundary operators over a ring are conjugate-transposed with ``RingArray.T``, which raises a
        ValueError if the ring has no involution.
        """
        dual_ops = [op.T for op in self.ops[::-1]]
        return ChainComplex(dual_ops, skip_validation=True)

    def op(self, degree: int) -> npt.NDArray[np.int_] | abstract.RingArray:
        """The boundary operator of this chain complex that acts on the module of a given degree."""
        from qldpc import abstract

        if not 0 <= degree <= self.num_links + 1:
            raise ValueError(
                f"Degree {degree} is out of range for a chain complex with {self.num_links} links"
            )
        if degree == 0:
            matrix = self.field.Zeros((0, self.ops[0].shape[0]))
            return matrix if self.ring is None else abstract.RingArray.build(matrix, self.ring)
        if degree == len(self._ops) + 1:
            matrix = self.field.Zeros((self.ops[-1].shape[1], 0))
            return matrix if self.ring is None else abstract.RingArray.build(matrix, self.ring)
        return self.ops[degree - 1]

    @staticmethod
    def tensor_product(
        chain_a: ChainComplex | npt.NDArray[np.int_] | abstract.RingArray,
        chain_b: ChainComplex | npt.NDArray[np.int_] | abstract.RingArray,
        field: int | type[galois.FieldArray] | None = None,
    ) -> ChainComplex:
        """Tensor product of two chain complexes.

        The tensor product of chain complexes C_A and C_B, respectively with modules (A_0, A_1, ...)
        and (B_0, B_1, ...), is a new chain complex C_P with modules (P_0, P_1, ...).  The module
        P_k of degree k can be written as a direct sum of tensor products ``A_i ⨂ B_j`` for which
        ``i+j=k``, that is:

        [1] ``P_k = ⨁_{i+j=k} A_i ⨂ B_j``.

        Elements of P_2, for example, can be written as vectors
        ``[a_2 ⨂ b_0, a_1 ⨂ b_1, a_0 ⨂ b_2]``, that concatenate different ``a_i ⨂ b_j ∈ A_i ⨂ B_j``.

        The boundary operator d_k in C_P is defined by its action on each "sector" (i, j), namely

        [2] ``d_{i+j}(a_i ⨂ b_j) = d_i^A(a_i) ⨂ b_j + (-1)^i a_i ⨂ d_j^B(b_j)``,

        where ``d_i^A`` and ``d_j^B`` are boundary operators of C_A and C_B.

        In practice, to construct a boundary operator d_k we build a block matrix whose rows and
        columns correspond, respectively, to sectors of P_{k-1} and P_k.  We then populate this
        block matrix by the maps between sectors of P_k and P_{k-1} that are induced by the
        definition of d_{i+j}.
        """
        from qldpc import abstract

        if not isinstance(chain_a, ChainComplex):
            chain_a = ChainComplex([chain_a], field=field)
        if not isinstance(chain_b, ChainComplex):
            chain_b = ChainComplex([chain_b], field=field)
        if chain_a.field is not chain_b.field or chain_a.ring != chain_b.ring:
            raise ValueError("Incompatible chain complexes: different base fields or rings")
        if chain_a.ring is not None and not chain_a.ring.is_commutative:
            raise ValueError(
                "Tensor products of chain complexes over non-commutative rings are not supported"
            )

        chain_field = chain_a.field

        def get_identity(
            size: int, op: npt.NDArray[Any]
        ) -> galois.FieldArray | npt.NDArray[np.int_]:
            """An identity block of a given size, to take a Kronecker product with an operator.

            Over a field, it is an array of the field, since galois takes Kronecker products only
            of arrays of one field.  It has the operator's dtype, so that the product keeps that
            dtype.  Over a ring, it is an integer array, since galois cannot multiply a field array
            by a ring array.
            """
            if chain_a.ring is None:
                return chain_field.Identity(size, dtype=op.dtype)
            return np.identity(size, dtype=int)

        def get_block_index(deg_a: int, deg_b: int) -> int:
            """Index of the "sector" with the given degrees in the direct sum of two chains."""
            max_deg_a = min(chain_a.num_links, deg_a + deg_b)
            return max_deg_a - deg_a

        def get_zero_block(
            row_degs: tuple[int, int], col_degs: tuple[int, int]
        ) -> galois.FieldArray:
            """Get a zero matrix to fill in a block of a total boundary operator."""
            row_deg_a, row_deg_b = row_degs
            col_deg_a, col_deg_b = col_degs
            rows = chain_a.dim(row_deg_a) * chain_b.dim(row_deg_b)
            cols = chain_a.dim(col_deg_a) * chain_b.dim(col_deg_b)
            return chain_field.Zeros((rows, cols))

        matrices: list[npt.NDArray[Any]] = []
        for degree in range(1, chain_a.num_links + chain_b.num_links + 1):
            # fill in zero blocks of the total boundary operator
            blocks: list[list[npt.NDArray[Any]]] = [
                [
                    get_zero_block(row_degs, col_degs)
                    for col_degs in _get_degree_pairs(chain_a, chain_b, degree)
                ]
                for row_degs in _get_degree_pairs(chain_a, chain_b, degree - 1)
            ]

            # fill in nonzero blocks of the total boundary operator
            for col, (deg_a, deg_b) in enumerate(_get_degree_pairs(chain_a, chain_b, degree)):
                op_a = chain_a.op(deg_a)
                op_b = chain_b.op(deg_b)
                if deg_a:
                    row = get_block_index(deg_a - 1, deg_b)
                    iden_b = get_identity(op_b.shape[1], op_a)
                    blocks[row][col] = np.kron(op_a, iden_b)
                if deg_b:
                    row = get_block_index(deg_a, deg_b - 1)
                    iden_a = get_identity(op_a.shape[1], op_b)
                    blocks[row][col] = np.kron(iden_a, op_b) * (-1) ** deg_a

            matrices.append(np.block(blocks))

        if chain_a.ring is None:
            return ChainComplex([op.view(chain_field) for op in matrices], skip_validation=True)
        # rebuild each operator through RingArray.build to coerce every entry into a ring member
        ops = [abstract.RingArray.build(matrix, chain_a.ring) for matrix in matrices]
        return ChainComplex(ops, skip_validation=True)

    @staticmethod
    def balanced_product(
        chain_a: ChainComplex,
        chain_b: ChainComplex,
        symmetries_a: Sequence[abstract.GroupMember | Sequence[Iterable[int]]],
        symmetries_b: Sequence[abstract.GroupMember | Sequence[Iterable[int]]],
    ) -> ChainComplex:
        """Balanced product of two chain complexes.

        A symmetry of a chain complex is a list of permutations ``(p_0, p_1, ..., p_n)`` of the
        bases of its modules ``(A_0, A_1, ..., A_n)``, such that every boundary operator satisfies
        ``d_k[p_{k-1}][:, p_k] == d_k``.  Here each permutation ``p_k`` is a sequence that lists the
        image ``p_k[j]`` of every basis element ``j``, or a SymPy permutation, which fixes the basis
        elements beyond its size.  Equivalently, the linear maps that send each basis element ``j``
        of ``A_k`` to ``p_k[j]`` commute with the boundary operators.  A symmetry can also be a
        single :class:`qldpc.abstract.GroupMember`, or other SymPy permutation, of the bases of all
        modules in order of degree, which maps the basis of each module to itself.  For example,
        ``GroupMember(p_0) @ GroupMember(p_1)`` is a symmetry of a chain complex with one link if
        ``(p_0, p_1)`` is.

        The balanced product of two chain complexes, each with a list of symmetries, is the quotient
        of their tensor product that identifies every basis element ``a ⨂ b`` with
        ``g_a(a) ⨂ g_b(b)`` for every pair of symmetries ``(g_a, g_b)`` in
        ``zip(symmetries_a, symmetries_b)``.  The basis of the balanced product thereby consists of
        orbits of the group generated by these pairs, which need not act freely.  Within each sector
        ``A_i ⨂ B_j`` of the tensor product, orbits are ordered by their smallest element
        ``(a, b)``.  Without symmetries, the balanced product is the tensor product.

        A boundary operator of the balanced product maps the orbit of ``a ⨂ b`` to the boundary of
        ``a ⨂ b`` in the tensor product (see :meth:`tensor_product`), with each term replaced by its
        orbit.  Coefficients of terms in the same orbit add up, and can cancel.  The result does not
        depend on the choice of ``a ⨂ b`` within its orbit, because symmetries commute with boundary
        operators.  Unlike tensor products, balanced products require chain complexes whose boundary
        operators are matrices over a finite field, not ``RingArray`` instances.

        Section IV of https://arxiv.org/abs/2012.09271 instead identifies ``a h ⨂ b`` with
        ``a ⨂ h b``, for a group that acts on the first chain complex from the right and on the
        second from the left.  The two definitions agree if the group element ``h`` paired with
        ``(g_a, g_b)`` acts on the first chain complex by the inverse of ``g_a``, and on the second
        by ``g_b``.

        Args:
            chain_a: The first chain complex.
            chain_b: The second chain complex, over the same field as the first.
            symmetries_a: Symmetries of the first chain complex.
            symmetries_b: Symmetries of the second chain complex, which are paired with those of the
                first, so that there must be as many.

        References:

        - https://errorcorrectionzoo.org/c/balanced_product
        - Section IV of https://arxiv.org/abs/2012.09271
        """
        if chain_a.ring is not None or chain_b.ring is not None:
            raise ValueError("Balanced products of chain complexes over rings are not supported")
        if chain_a.field is not chain_b.field:
            raise ValueError("Balanced products require chain complexes over the same field")
        if len(symmetries_a) != len(symmetries_b):
            raise ValueError("Balanced products require the same number of symmetries per complex")
        perms_a = [
            chain_a._get_symmetry_perms(symmetry, f"symmetries_a[{index}]")
            for index, symmetry in enumerate(symmetries_a)
        ]
        perms_b = [
            chain_b._get_symmetry_perms(symmetry, f"symmetries_b[{index}]")
            for index, symmetry in enumerate(symmetries_b)
        ]

        # for each degree, label the basis-element pairs of each sector (deg_a, deg_b) by the
        # indices of their orbits in the basis of the balanced product
        orbit_labels: list[dict[tuple[int, int], npt.NDArray[np.int_]]] = []
        dims = []
        for degree in range(chain_a.num_links + chain_b.num_links + 1):
            sector_labels = {}
            dim = 0
            for deg_a, deg_b in _get_degree_pairs(chain_a, chain_b, degree):
                labels = _get_diagonal_orbits(
                    (chain_a.dim(deg_a), chain_b.dim(deg_b)),
                    [(perm_a[deg_a], perm_b[deg_b]) for perm_a, perm_b in zip(perms_a, perms_b)],
                )
                sector_labels[deg_a, deg_b] = labels + dim
                dim += int(labels.max(initial=-1)) + 1
            orbit_labels.append(sector_labels)
            dims.append(dim)

        # map one representative of each orbit through the tensor-product boundary operator
        ops = []
        for degree in range(1, len(orbit_labels)):
            op = chain_a.field.Zeros((dims[degree - 1], dims[degree]))
            target_labels = orbit_labels[degree - 1]
            for (deg_a, deg_b), labels in orbit_labels[degree].items():
                cols, representatives = np.unique(labels, return_index=True)
                reps_a, reps_b = np.divmod(representatives, labels.shape[1])
                if deg_a:
                    rows = target_labels[deg_a - 1, deg_b][:, reps_b]
                    np.add.at(op, (rows, cols), chain_a.op(deg_a)[:, reps_a])
                if deg_b:
                    rows = target_labels[deg_a, deg_b - 1][reps_a, :].T
                    vals = chain_b.op(deg_b)[:, reps_b]
                    np.add.at(op, (rows, cols), -vals if deg_a % 2 else vals)
            ops.append(op)

        return ChainComplex(ops)

    def _validate_ops(self) -> None:
        """Validate the consistency of the boundary operators in this chain complex."""
        for op_a, op_b in zip(self.ops, self.ops[1:]):
            if op_a.shape[1] != op_b.shape[0] or np.any(op_a @ op_b):
                raise ValueError(
                    "Condition for a chain complex not satisfied:\n"
                    "Neighboring boundary operators of a chain complex must compose to zero"
                )

    def _get_symmetry_perms(
        self, symmetry: abstract.GroupMember | Sequence[Iterable[int]], name: str
    ) -> list[list[int]]:
        """Validate a symmetry of this chain complex, and return its permutations as lists."""
        dims = [self.dim(degree) for degree in range(self.num_links + 1)]
        perms = get_block_permutations(symmetry, dims, name)
        for degree in range(1, self.num_links + 1):
            op = self.op(degree)
            if not np.array_equal(op[perms[degree - 1]][:, perms[degree]], op):
                raise ValueError(
                    f"{name} is not a symmetry: it changes the boundary operator on degree {degree}"
                )
        return perms


def _get_degree_pairs(
    chain_a: ChainComplex, chain_b: ChainComplex, degree: int
) -> Iterator[tuple[int, int]]:
    """Yield pairs of chain degrees that add up to a total degree."""
    min_deg_a = max(degree - chain_b.num_links, 0)
    max_deg_a = min(chain_a.num_links, degree)
    for deg_a in range(max_deg_a, min_deg_a - 1, -1):
        yield deg_a, degree - deg_a


def _get_diagonal_orbits(
    shape: tuple[int, int], perm_pairs: Sequence[tuple[list[int], list[int]]]
) -> npt.NDArray[np.int_]:
    """Label pairs (a, b) of points by their orbits under paired permutations.

    Each pair ``(p_a, p_b)`` in ``perm_pairs`` maps ``(a, b)`` to ``(p_a[a], p_b[b])``.  Orbits are
    labeled 0, 1, ... in order of their smallest pair in row-major order.
    """
    import scipy.sparse.csgraph  # imported on first use, to keep "import qldpc" fast

    pairs = np.arange(shape[0] * shape[1]).reshape(shape)
    sources = np.tile(pairs.ravel(), len(perm_pairs))
    targets = np.array(
        [pairs[perm_a][:, perm_b].ravel() for perm_a, perm_b in perm_pairs], dtype=int
    )
    graph = scipy.sparse.coo_array(
        (np.ones(sources.size), (sources, targets.ravel())), shape=(pairs.size,) * 2
    )
    _, components = scipy.sparse.csgraph.connected_components(graph, directed=False)
    _, smallest_pairs = np.unique(components, return_index=True)
    return np.argsort(np.argsort(smallest_pairs))[components].reshape(shape)
