# SPDX-License-Identifier: Apache-2.0

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------
from __future__ import annotations

import importlib
import os
import pathlib
import posixpath
import sys
import typing
import urllib.parse

import docutils.nodes
import sphinx.errors
import sphinx.transforms

sys.path.insert(0, os.path.abspath("../../src"))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "qLDPC"
# Sphinx renders this as "(c) Copyright {copyright}."
copyright = (  # pylint:disable=redefined-builtin
    "2023-May 2024 The qLDPC Authors and Infleqtion Inc.; June 2024-present The qLDPC Authors"
)
author = "Michael A. Perlin"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

# see https://www.sphinx-doc.org/en/master/usage/extensions/index.html
extensions = [
    "autoapi.extension",
    "nbsphinx",
    "sphinx.ext.autodoc",
    "sphinx.ext.extlinks",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "IPython.sphinxext.ipython_console_highlighting",
]

# Render "Attributes:" sections as :ivar: fields.  Otherwise napoleon emits an attribute directive
# for each entry, which duplicates the attribute that AutoAPI documents for the dataclass field.
napoleon_use_ivar = True

# the repository, and the revision of it that the site documents: the commit that Read the Docs
# builds, or else main
_GITHUB = "https://github.com/qLDPCOrg/qLDPC"
_REVISION = os.environ.get("READTHEDOCS_GIT_COMMIT_HASH") or "main"

# Link from a public docstring to a document of the repository on GitHub, at the revision that the
# site documents: a guide by its path under src/qldpc/, as in
# :guide:`codes/distance/brouwer_zimmermann.md#sec-completion-tables`, and any other document by its
# path from the root of the repository, as in :repo:`experiments/README.md`.  Pages under
# docs/source/ link to these documents by relative paths instead (see _RepositoryLinks).
extlinks = {
    "guide": (f"{_GITHUB}/blob/{_REVISION}/src/qldpc/%s", "%s"),
    "repo": (f"{_GITHUB}/blob/{_REVISION}/%s", "%s"),
}

# Text in single backticks names a Python object, as in `qldpc.codes.CyclicCode`: the site links it
# to the object's documentation, and GitHub, which renders reStructuredText without Sphinx, shows it
# in italics.
default_role = "py:obj"

_REPOSITORY = pathlib.Path(__file__).resolve().parents[2]


class _RepositoryLinks(sphinx.transforms.SphinxTransform):
    """Link each relative link to a file or directory that the site does not build to GitHub.

    The pages under docs/source/ link to the files and directories of the repository by relative
    paths, which GitHub resolves when it shows a page.  This transform links each such link that
    names no page of the site to its file or directory on GitHub, at the revision that the site
    documents, and leaves each link to a page of the site to nbsphinx, which turns it into a link
    between pages.  It warns on a link to a page under autoapi/, which the docs build generates and
    GitHub cannot show, and on a link to a file or directory that does not exist.

    It runs after docutils' AnonymousHyperlinks transform (priority 440), which gives each anonymous
    link its address, and before nbsphinx's RewriteLocalLinks transform (priority 500), so that it
    reads the links as written; setup() fails unless nbsphinx's transform has the greater
    priority.  Whether a link names a page of the site is decided by its path from the source
    directory, since the notebooks under docs/source/examples/ are symbolic links to files outside
    it.  A notebook's links to other files are relative to the notebook under examples/, as GitHub
    reads them.
    """

    default_priority = 450

    def apply(self) -> None:
        """Check and rewrite the relative links of the document."""
        from sphinx.util import logging

        logger = logging.getLogger(__name__)
        page = pathlib.Path(self.env.doc2path(self.env.docname)).resolve()
        # links with their addresses, and targets such as ".. _name: path" for links by name
        targets = [
            node
            for node in self.document.findall(docutils.nodes.target)
            if not isinstance(node.parent, docutils.nodes.TextElement)
        ]
        for node in [*self.document.findall(docutils.nodes.reference), *targets]:
            address = node.get("refuri", "")
            if (parts := _split_relative_link(address)) is None:
                continue
            path = urllib.parse.unquote(parts.path)
            if _get_source_path(self.env, path).split("/")[0] == "autoapi":
                logger.warning(f"link to a generated API page: {address}", location=node)
                continue
            if self.env.path2doc(_get_source_path(self.env, path)) in self.env.found_docs:
                continue
            target = (page.parent / path).resolve()
            if not target.exists() or not target.is_relative_to(_REPOSITORY):
                logger.warning(
                    f"link to a missing file of the repository: {address}", location=node
                )
                continue
            kind = "tree" if target.is_dir() else "blob"
            path = target.relative_to(_REPOSITORY).as_posix()
            address = f"{_GITHUB}/{kind}/{_REVISION}/{path}".removesuffix("/.")
            address += f"?{parts.query}" if parts.query else ""
            node["refuri"] = address + (f"#{parts.fragment}" if parts.fragment else "")


def _warn_on_unresolved_page_links(app: typing.Any, doctree: typing.Any) -> None:
    """Warn when nbsphinx leaves a link to a page of the site unresolved.

    _RepositoryLinks leaves each relative link to a page of the site to nbsphinx, so a link that is
    still relative once the document is read would stay a raw link to the page's source path,
    instead of a link to the rendered page.
    """
    from sphinx.util import logging

    for node in doctree.findall(docutils.nodes.reference):
        address = node.get("refuri", "")
        if (parts := _split_relative_link(address)) is None:
            continue
        source_path = _get_source_path(app.env, urllib.parse.unquote(parts.path))
        if app.env.path2doc(source_path) in app.env.found_docs:
            logging.getLogger(__name__).warning(
                f"link to a page of the site that nbsphinx left unresolved: {address}",
                location=node,
            )


def _split_relative_link(address: str) -> urllib.parse.SplitResult | None:
    """Split a link's address if it is a relative path, as in "guide.md?plain=1#section".

    Return None for any other address, such as a URL, a path from the root of a host, as in
    "/path" or "//host/path", or a link within its page, as in "#section" or "?query".
    """
    parts = urllib.parse.urlsplit(address)
    if parts.scheme or parts.netloc or not parts.path or parts.path.startswith("/"):
        return None
    return parts


def _get_source_path(env: typing.Any, path: str) -> str:
    """The path from the source directory that a relative path in the current document names."""
    return posixpath.normpath(posixpath.join(posixpath.dirname(env.docname), path))


def _resolve_section_links(
    app: typing.Any, env: typing.Any, node: typing.Any, contnode: typing.Any
) -> typing.Any:
    """Resolve a relative link to a section of a page by any id of the section, such as its label.

    nbsphinx turns a link such as `text <contributing/index.rst#development-installation>`__ into a
    reference to a label that it makes from the first id of the section.  When a Sphinx label, as in
    ".. _development-installation:", precedes a heading with the same text, that first id is an
    automatic one, such as "id2", so this handler resolves the reference to any id of the page.
    """
    if node.get("refdomain") != "std" or node.get("reftype") != "ref":
        return None
    path, _, fragment = node.get("reftarget", "").partition("#")
    docname = path.removeprefix("/").removesuffix(".rst")
    if not path.startswith("/") or docname not in env.found_docs:
        return None
    if fragment not in env.get_doctree(docname).ids:
        return None
    from sphinx.util.nodes import make_refnode

    return make_refnode(app.builder, node["refdoc"], docname, fragment, contnode)


# use the pre-executed outputs in notebooks
nbsphinx_execute = "never"

# Pin MathJax to v3.  nbsphinx requests MathJax on every notebook page, so leaving the major version
# to Sphinx's default would silently change how the published notebooks typeset their inline TeX.
# https://www.sphinx-doc.org/en/master/usage/extensions/math.html#module-sphinx.ext.mathjax
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"

autoapi_dirs = [
    "../../src/qldpc",
]
autoapi_type = "python"

# Note: "imported-members" is intentionally omitted.  Including it re-documents every object on each
# parent package's page (e.g. classes defined in qldpc/codes/quantum/surface.py would also appear on
# the qldpc.codes and qldpc.codes.quantum pages), which both roughly doubles the number of
# pages/warnings and produces ambiguous cross-references.  Each object is instead documented once,
# on the page of the module that defines it.
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]

autoapi_ignore = ["*_test.py", "*conftest.py"]

# Keep AutoAPI's generated .rst files on disk through the whole build.  With the default (False),
# AutoAPI removes them before the HTML writer copies page sources (html_copy_source), which makes
# the build fail intermittently with "autoapi/.../index.rst does not exist" under recent Sphinx.
# (These files land in docs/source/autoapi, which is gitignored.)
autoapi_keep_files = True

autoapi_member_order = "groupwise"


def _skip_decoder_specification_helpers(
    app: object, what: str, name: str, obj: object, skip: bool | None, options: object
) -> bool | None:
    """Skip static AutoAPI entries of generated decoder specification helpers.

    Helpers such as ``bp_osd = decoder_spec(...)`` are assignments, so AutoAPI, which reads source
    statically, would render them as data with no signature.  decoders/reference.rst documents them
    instead with autodoc, which inspects their runtime signatures and docstrings.
    """
    if what != "data":
        return skip
    from qldpc.decoders.construction.specs import DecoderSpec

    module_name, _, attribute = name.rpartition(".")
    value = getattr(importlib.import_module(module_name), attribute, None)
    return_annotation = getattr(value, "__annotations__", {}).get("return")
    if typing.get_origin(return_annotation) is DecoderSpec:
        return True
    return skip


def _resolve_package_reexports(
    app: typing.Any, env: typing.Any, node: typing.Any, contnode: typing.Any
) -> typing.Any:
    """Resolve references to names that a qLDPC package re-exports from one of its modules.

    AutoAPI documents each object only in the module that defines it (see autoapi_options), but type
    annotations and docstrings name objects by the paths that code imports them from, such as
    qldpc.objects.Pauli.  This handler resolves such a reference, or a reference to a member of such
    an object, such as qldpc.abstract.GroupMember.to_matrix, to the documented object.
    """
    if node.get("refdomain") != "py":
        return None
    names = node.get("reftarget", "").split(".")
    if names[0] != "qldpc":
        return None
    # split the target into a package, a name that it re-exports, and the name of a member, if any
    for index in range(len(names) - 1, 0, -1):
        try:
            package = importlib.import_module(".".join(names[:index]))
            break
        except ImportError:
            pass
    else:
        return None
    attribute = names[index]
    if attribute not in getattr(package, "__all__", ()):
        return None

    objects = env.get_domain("py").objects
    definitions = [
        name
        for name in objects
        if name.startswith(f"{package.__name__}.")
        and name.endswith(f".{attribute}")
        and getattr(sys.modules.get(name.rpartition(".")[0]), attribute, None)
        is getattr(package, attribute)
    ]
    if len(definitions) != 1:
        return None
    target = ".".join([definitions[0], *names[index + 1 :]])
    if target not in objects:
        return None
    from sphinx.util.nodes import make_refnode

    entry = objects[target]
    return make_refnode(app.builder, node["refdoc"], entry.docname, entry.node_id, contnode, target)


_PYTHON_DOCS = "https://docs.python.org/3/library"

# The documentation of the external objects that the API reference names in code style (see
# _resolve_external_references), keyed by the names that references use, with names from typing
# qualified.  The strict docs build must not need network access, so it cannot fetch the inventories
# that intersphinx would use to find these.
_EXTERNAL_DOCS = {
    "UserWarning": f"{_PYTHON_DOCS}/exceptions.html#UserWarning",
    "ValueError": f"{_PYTHON_DOCS}/exceptions.html#ValueError",
    "abc.ABC": f"{_PYTHON_DOCS}/abc.html#abc.ABC",
    "collections.abc.Hashable": f"{_PYTHON_DOCS}/collections.abc.html#collections.abc.Hashable",
    "collections.abc.Mapping": f"{_PYTHON_DOCS}/collections.abc.html#collections.abc.Mapping",
    "enum.Enum": f"{_PYTHON_DOCS}/enum.html#enum.Enum",
    "enum.ReprEnum": f"{_PYTHON_DOCS}/enum.html#enum.ReprEnum",
    "float": f"{_PYTHON_DOCS}/functions.html#float",
    "int": f"{_PYTHON_DOCS}/functions.html#int",
    "list": f"{_PYTHON_DOCS}/stdtypes.html#list",
    "typing.Any": f"{_PYTHON_DOCS}/typing.html#typing.Any",
    "typing.Generic": f"{_PYTHON_DOCS}/typing.html#typing.Generic",
    "typing.NamedTuple": f"{_PYTHON_DOCS}/typing.html#typing.NamedTuple",
    "typing.Protocol": f"{_PYTHON_DOCS}/typing.html#typing.Protocol",
    "ldpc.BeliefFindDecoder": "https://software.roffe.eu/ldpc/ldpc/belief_find_decoder.html",
    "ldpc.BpOsdDecoder": "https://software.roffe.eu/ldpc/ldpc/bposd_decoder.html",
    "ldpc.bplsd_decoder.BpLsdDecoder": "https://software.roffe.eu/ldpc/ldpc/bplsd_decoder.html",
    "networkx.DiGraph": "https://networkx.org/documentation/stable/reference/classes/digraph.html",
    "numpy.dtype": "https://numpy.org/doc/stable/reference/generated/numpy.dtype.html",
    "numpy.ndarray": "https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html",
    "numpy.object_": "https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.object_",
    "pymatching.Matching": (
        "https://pymatching.readthedocs.io/en/stable/api.html#pymatching.matching.Matching"
    ),
    "sympy.combinatorics.Permutation": (
        "https://docs.sympy.org/latest/modules/combinatorics/permutations.html"
        "#sympy.combinatorics.permutations.Permutation"
    ),
}


def _resolve_external_references(
    app: typing.Any, env: typing.Any, node: typing.Any, contnode: typing.Any
) -> typing.Any:
    """Link references to the objects in _EXTERNAL_DOCS to their documentation.

    Only references in code style, such as those in docstrings and lists of base classes, are
    linked.  Signatures and lists of raised exceptions also name external objects that
    _EXTERNAL_DOCS omits, such as bool and TypeError, so linking names there would link some names
    but not others.

    An unqualified name from typing, such as Protocol, resolves only in a module that imports it
    from typing.
    """
    from docutils import nodes

    if node.get("refdomain") != "py" or not isinstance(contnode, nodes.literal):
        return None
    target = node.get("reftarget", "")
    module_name = node.get("py:module")
    if (
        module_name
        and hasattr(typing, target)
        and getattr(importlib.import_module(module_name), target, None) is getattr(typing, target)
    ):
        target = f"typing.{target}"
    if target not in _EXTERNAL_DOCS:
        return None
    reference = nodes.reference(
        "", "", internal=False, refuri=_EXTERNAL_DOCS[target], reftitle=target
    )
    reference.append(contnode)
    return reference


def _warn_on_missing_tuning_reference(
    app: typing.Any, env: typing.Any, node: typing.Any, contnode: typing.Any
) -> None:
    """Warn on a reference into the private tuning module that no documented object resolves.

    exact_search_tuning.rst documents qldpc.codes.distance._tuning, and refers to its fields and
    constants by name.  Sphinx resolves Python references only leniently unless nitpicky mode is on,
    which would report thousands of unrelated references, so this handler makes a renamed or removed
    name of that module fail the strict build.  It runs after every handler that could resolve the
    reference.
    """
    if node.get("refdomain") != "py":
        return
    module = "qldpc.codes.distance._tuning"
    target = node.get("reftarget", "")
    # Within the module, a reference to a name of the module is the record, a field of it, a
    # function, or an upper-case constant; other names, such as int, belong to other modules.
    local = node.get("py:module") == module and (
        target.partition(".")[0] in ("SearchTuning", "get_tuning", "use_tuning") or target.isupper()
    )
    if target.startswith(f"{module}.") or local:
        from sphinx.util import logging

        logging.getLogger(__name__).warning(
            f"unresolved reference to {target!r} in {module}", location=node
        )


# Pages that docstrings cite but that the site's navigation does not list, such as the page on the
# private settings of exact searches.  An ":orphan:" field in such a page would also show on GitHub,
# so conf.py marks them instead.
_ORPHAN_PAGES = frozenset({"exact_search_tuning"})


def _mark_orphan_pages(app: typing.Any, docname: str, source: list[str]) -> None:
    """Mark each page of _ORPHAN_PAGES as an orphan, which no toctree needs to include."""
    if docname in _ORPHAN_PAGES:
        source[0] = ":orphan:\n\n" + source[0]


def setup(app: typing.Any) -> None:
    """Register the transform and the Sphinx event handlers."""
    import nbsphinx

    # _RepositoryLinks must read the links before nbsphinx rewrites them
    if nbsphinx.RewriteLocalLinks.default_priority <= _RepositoryLinks.default_priority:
        raise sphinx.errors.ExtensionError(
            "nbsphinx's RewriteLocalLinks must have a greater priority than _RepositoryLinks, which"
            " must read the links of the docs pages before nbsphinx rewrites them"
        )
    app.connect("autoapi-skip-member", _skip_decoder_specification_helpers)
    app.add_transform(_RepositoryLinks)
    app.connect("source-read", _mark_orphan_pages)
    app.connect("doctree-read", _warn_on_unresolved_page_links)
    app.connect("missing-reference", _resolve_package_reexports)
    app.connect("missing-reference", _resolve_section_links)
    app.connect("missing-reference", _resolve_external_references)
    app.connect("missing-reference", _warn_on_missing_tuning_reference, priority=900)


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"
