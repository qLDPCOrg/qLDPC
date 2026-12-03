# SPDX-License-Identifier: Apache-2.0

"""Collect the best code of each size from a campaign's logs, and the data computed from them.

Run with ``python -m experiments.code_annealing.collect_data [--scrape] [--test]``.  The script
keeps the best code of each size from every search in the logs and from the code files already in
``data/``, recounts each exactly, and writes its files to ``data/`` of the results directory.  It
writes the LaTeX tables and listings only if the newest scrape of qecdb.org matches the codes:
``--scrape`` takes a new one, which needs network access.
"""

from __future__ import annotations

from collections.abc import Sequence

from .analysis import collect_annealed_codes, half_supports, latex_tables, scrape_qecdb
from .core.cli import (
    add_results_dir_argument,
    add_test_argument,
    get_results_dir,
    make_parser,
    run_step,
)
from .core.paths import find_code_files


def main(argv: Sequence[str] | None = None) -> None:
    """Collect the best codes of the logs, compute tables from them, and write the LaTeX files."""
    parser = make_parser(__doc__)
    parser.add_argument(
        "--scrape",
        action="store_true",
        help="query qecdb.org and save today's comparison to a dated data file",
    )
    add_results_dir_argument(parser)
    add_test_argument(parser)
    args = parser.parse_args(argv)

    results_dir = get_results_dir(args)
    options = ["--results-dir", str(results_dir)]
    run_step("collect_annealed_codes", collect_annealed_codes.main, options)
    run_step("half_supports", half_supports.main, options)
    if args.scrape:
        run_step("scrape_qecdb", scrape_qecdb.main, options)
    scraped = scrape_qecdb.find_data_file(results_dir)
    if scraped is None:
        print("\nSkipping latex_tables: no earlier scrape, and --scrape was not given")
        return
    try:
        scrape_qecdb.read_best_known(find_code_files(results_dir), scraped)
    except ValueError as error:
        print(f"\nSkipping latex_tables: {error}; use --scrape")
        return
    run_step("latex_tables", latex_tables.main, options)


if __name__ == "__main__":
    main()
