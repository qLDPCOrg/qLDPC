#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Build the documentation strictly, then check the rendered HTML for malformed docstrings."""

import html
import os
import pathlib
import re
import shutil
import sys
import sysconfig

import checks_superstaq as checks

PARAGRAPH_PATTERN = re.compile(r"<p>(.*?)</p>", re.DOTALL)
HEADING_PATTERN = re.compile(r"<h([2-6])[^>]*>(.*?)</h\1>", re.DOTALL)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
EDITOR_WARNING_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:!!![^!\n]*!!!|(?:warnings?|notes?|cautions?|important|tip|todo):\s+\S)",
    re.IGNORECASE,
)
COLLAPSED_LIST_PATTERN = re.compile(r"(?:^|\n)\s*(?:[-+*]|[0-9]+[.)])\s+\S")
MALFORMED_CONTINUATION_PATTERN = re.compile(r"<li>\s*<dl", re.DOTALL)


def run(*args: str, exit_on_failure: bool = False) -> int:
    """Build the docs strictly from scratch, then check the API pages for malformed docstrings.

    This deletes ``docs/build`` first, since an incremental build hides the warnings of unchanged
    pages and leaves stale API pages for the docstring check.  Given ``--skip build_docs``, it does
    nothing.

    Args:
        *args: Command-line arguments, as ``checks_superstaq.build_docs.run`` takes them.
        exit_on_failure: Whether to exit, rather than return, on failure.

    Returns:
        0 if the docs build and their docstrings pass, and a failing exit code otherwise.
    """
    parser = checks.check_utils.get_check_parser(no_files=True)
    parser.description = __doc__
    parsed_args, _ = parser.parse_known_intermixed_args(args)
    if "build_docs" in parsed_args.skip:
        return 0

    try:
        shutil.rmtree(pathlib.Path(__file__).parents[1] / "docs" / "build")
    except FileNotFoundError:
        pass
    result = checks.build_docs.run(*args) or validate_rendered_docstrings()
    if exit_on_failure and result:
        sys.exit(result)
    return result


def ensure_sphinx_on_path() -> None:
    """Prefer the sphinx-build installed alongside the active Python interpreter."""
    scripts_dir = sysconfig.get_path("scripts")
    if shutil.which("sphinx-build", path=scripts_dir):
        os.environ["PATH"] = scripts_dir + os.pathsep + os.environ.get("PATH", "")


def ensure_pandoc_on_path() -> None:
    """If PATH has no pandoc, add the directory of the one that pypandoc finds.

    nbsphinx finds pandoc only on PATH, but pypandoc also finds copies outside it, such as the one
    bundled by pypandoc-binary.
    """
    if shutil.which("pandoc"):
        return
    try:
        import pypandoc
    except ImportError:
        return
    try:
        pandoc = pypandoc.get_pandoc_path()
    except OSError:
        return
    os.environ["PATH"] = os.path.dirname(pandoc) + os.pathsep + os.environ.get("PATH", "")


def validate_rendered_docstrings() -> int:
    """Return 1 if ``docs/build/html/autoapi`` has no API pages or one shows a malformed docstring.

    Sphinx renders some malformed docstrings without a warning, as when it renders a list or a note
    as a plain paragraph.  This prints each problem.
    """
    api_docs = pathlib.Path(__file__).parents[1] / "docs" / "build" / "html" / "autoapi"
    problems: list[str] = []
    pages = sorted(api_docs.rglob("*.html"))
    if not pages:
        print(f"Rendered API documentation not found under {api_docs}", file=sys.stderr)
        return 1

    # inspect rendered paragraphs for structures that should have become admonitions or lists
    for path in pages:
        rendered_page = path.read_text(encoding="utf-8")
        for paragraph in PARAGRAPH_PATTERN.finditer(rendered_page):
            text = html.unescape(HTML_TAG_PATTERN.sub("", paragraph.group(1)))
            line_number = rendered_page.count("\n", 0, paragraph.start()) + 1
            location = f"{path.relative_to(api_docs)}:{line_number}"
            excerpt = " ".join(text.split())[:80]
            if EDITOR_WARNING_PATTERN.search(text):
                problems.append(f"{location}: editor-style warning or note: {excerpt}")
            if COLLAPSED_LIST_PATTERN.search(text):
                problems.append(f"{location}: list rendered as plain paragraph text: {excerpt}")

        for continuation in MALFORMED_CONTINUATION_PATTERN.finditer(rendered_page):
            line_number = rendered_page.count("\n", 0, continuation.start()) + 1
            location = f"{path.relative_to(api_docs)}:{line_number}"
            problems.append(f"{location}: list continuation rendered as a definition list")

        for heading in HEADING_PATTERN.finditer(rendered_page):
            # drop the link icon, U+F0C1, that the theme appends to each heading
            text = (
                html.unescape(HTML_TAG_PATTERN.sub("", heading.group(2)))
                .replace("\uf0c1", "")
                .strip()
            )
            if text.endswith(":"):
                line_number = rendered_page.count("\n", 0, heading.start()) + 1
                location = f"{path.relative_to(api_docs)}:{line_number}"
                problems.append(f"{location}: editor-style heading: {text}")

    if not problems:
        return 0

    print("Rendered API documentation contains malformed docstrings:", file=sys.stderr)
    for problem in problems:
        print(f"- {problem}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    ensure_sphinx_on_path()
    ensure_pandoc_on_path()
    sys.exit(run(*sys.argv[1:]))
