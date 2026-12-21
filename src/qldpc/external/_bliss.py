# SPDX-License-Identifier: Apache-2.0

"""Optional integration with the bliss graph-automorphism tool, through the pybliss package."""

from __future__ import annotations

import importlib.util
import types
from typing import Any

import numpy as np
import numpy.typing as npt


def get_matrix_automorphism_generators(matrix: npt.NDArray[np.int_]) -> list[list[int]]:
    """Generators of the automorphism group of a matrix.

    An automorphism of an ``m × n`` matrix ``H`` is a permutation ``p`` of ``range(m + n)`` that
    maps rows to rows and columns to columns while leaving ``H`` invariant, in the sense that
    ``H[p_rows][:, p_cols] == H`` for ``p_rows = p[:m]`` and ``p_cols = p[m:] - m``.  These
    automorphisms are computed from a colored graph of the rows and columns of ``H``.
    ``_get_matrix_graphs`` encodes the values of nonzero entries by row colors when possible,
    and otherwise by a colored vertex for each nonzero entry.

    References:

    - https://users.aalto.fi/~tjunttil/bliss/
    """
    pybliss = _get_pybliss()
    matrix = np.asarray(matrix)
    num_rows, num_cols = matrix.shape
    (graph,) = _get_matrix_graphs(pybliss, matrix)

    generators: list[list[int]] = []
    graph.find_automorphisms(
        pybliss.Stats(),
        lambda _, automorphism: generators.append(automorphism[: num_rows + num_cols].tolist()),
    )
    return generators


def get_matrix_isomorphism(
    matrix_a: npt.NDArray[np.int_], matrix_b: npt.NDArray[np.int_]
) -> list[int] | None:
    """An isomorphism from one matrix to another, if there is one, and None otherwise.

    An isomorphism from an ``m × n`` matrix ``A`` to a matrix ``B`` of the same shape is a
    permutation ``p`` of ``range(m + n)`` that maps rows to rows and columns to columns, such that
    ``A[i, j] == B[p[i], p[m + j] - m]`` for every row ``i`` and column ``j``.  Bliss finds it by
    comparing the canonical forms of the colored graphs returned by ``_get_matrix_graphs``.

    References:

    - https://users.aalto.fi/~tjunttil/bliss/
    """
    pybliss = _get_pybliss()
    matrix_a, matrix_b = np.asarray(matrix_a), np.asarray(matrix_b)
    if matrix_a.shape != matrix_b.shape:
        return None

    # Relabel the first graph canonically and undo the relabeling of the second.
    graphs = _get_matrix_graphs(pybliss, matrix_a, matrix_b)
    labelings = [
        np.asarray(graph.get_permutation_to_canonical_form(pybliss.Stats())) for graph in graphs
    ]
    if graphs[0].permute(labelings[0]).cmp(graphs[1].permute(labelings[1])) != 0:
        return None
    return np.argsort(labelings[1])[labelings[0]][: sum(matrix_a.shape)].tolist()


def is_installed() -> bool:
    """Return whether the optional pybliss package is discoverable."""
    return importlib.util.find_spec("pybliss") is not None


def _get_matrix_graphs(pybliss: types.ModuleType, *matrices: npt.NDArray[np.int_]) -> list[Any]:
    """Encode one matrix or a pair using the same representation and color palette.

    A row whose nonzero entries are equal is determined by their value and its support, as in
    binary CSS checks.  Coloring the row by that value and joining it to the columns of its
    support therefore preserves exactly the same row and column permutations as coloring each
    entry separately.  Zero rows get a distinct color, and no row can exchange with a column.
    """
    row_values = [matrix.max(axis=1, initial=0) for matrix in matrices]
    if all(
        np.all((matrix == 0) | (matrix == matrix_values[:, None]))
        for matrix, matrix_values in zip(matrices, row_values)
    ):
        values = np.unique(np.concatenate(row_values))
        return [
            _get_row_colored_graph(pybliss, matrix, np.searchsorted(values, matrix_values))
            for matrix, matrix_values in zip(matrices, row_values)
        ]
    values = np.unique(np.concatenate([matrix[np.nonzero(matrix)] for matrix in matrices]))
    return [_get_matrix_graph(pybliss, matrix, values) for matrix in matrices]


def _get_matrix_graph(
    pybliss: types.ModuleType, matrix: npt.NDArray[np.int_], values: npt.NDArray[np.int_]
) -> Any:
    """The colored graph of a matrix, whose automorphisms and isomorphisms are those of the matrix.

    The graph has a vertex for every row, column, and nonzero entry of the matrix, and colors the
    vertex of each entry by the index of its value in the sorted array ``values``.  Entry colors
    differ from those of rows and columns, or spurious automorphisms appear.
    """
    num_rows, num_cols = matrix.shape
    rows, cols = np.nonzero(matrix)
    entries = num_rows + num_cols + np.arange(rows.size)
    colors = np.concatenate(
        [
            np.zeros(num_rows, dtype=np.int32),
            np.ones(num_cols, dtype=np.int32),
            2 + np.searchsorted(values, matrix[rows, cols]).astype(np.int32),
        ]
    )
    edges = np.concatenate(
        [np.column_stack([rows, entries]), np.column_stack([entries, num_rows + cols])]
    )
    return _build_graph(pybliss, colors, edges)


def _get_row_colored_graph(
    pybliss: types.ModuleType, matrix: npt.NDArray[np.int_], row_colors: npt.NDArray[np.int_]
) -> Any:
    """The colored graph of a matrix whose rows are colored, as by the values of their entries.

    The graph has a vertex for every row and column, and an edge for every nonzero entry.  Row ``i``
    has the color ``1 + row_colors[i]``, and the columns have the color zero.
    """
    rows, cols = np.nonzero(matrix)
    colors = np.concatenate([1 + row_colors, np.zeros(matrix.shape[1], dtype=int)])
    return _build_graph(pybliss, colors, np.column_stack([rows, len(matrix) + cols]))


def _build_graph(
    pybliss: types.ModuleType, colors: npt.NDArray[np.int_], edges: npt.NDArray[np.int_]
) -> Any:
    """A pybliss graph with the given vertex colors and edges, each a row of two vertices.

    This builds the graph that ``pybliss.graph_from_numpy`` builds, from Python integers, which
    pybliss takes about 3 times faster than the NumPy integers that ``graph_from_numpy`` passes.
    """
    graph = pybliss.Graph(len(colors))
    for vertex, neighbor in edges.tolist():
        graph.add_edge(vertex, neighbor)
    for vertex, color in enumerate(colors.tolist()):
        graph.change_color(vertex, color)
    return graph


def _get_pybliss() -> types.ModuleType:
    """Import the optional pybliss package or raise an actionable error."""
    try:
        import pybliss
    except ModuleNotFoundError as error:
        if error.name != "pybliss":
            raise
        raise ModuleNotFoundError(
            "Matrix automorphisms and isomorphisms require the optional 'pybliss' package.  "
            "Install it with `pip install 'qldpc[bliss]'`."
        ) from error
    return pybliss
