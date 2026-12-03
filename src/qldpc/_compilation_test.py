# SPDX-License-Identifier: Apache-2.0

"""Tests for compiled functions, and for running their tests compiled or as plain Python.

They cover the disk cache, the registry of compiled-on-request functions, the switch to plain
Python, and the options of the compiled runs.  ``_compiled_code_rules_test.py`` checks the rules of
the code standard for compiled functions.
"""

from __future__ import annotations

import ast
import os
import pickle
import time
import types
from pathlib import Path
from typing import Any

import numba
import numpy as np
import numpy.typing as npt
import platformdirs
import pytest

import qldpc
from qldpc import conftest
from qldpc.conftest import run_python

from . import _compilation


@pytest.fixture(autouse=True)
def enable_compilation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile by default in each test here, even in a run with ``QLDPC_DISABLE_COMPILATION``."""
    monkeypatch.setattr(_compilation, "_DISABLED_BY_VARIABLE", False)


def test_registered_functions_switch_between_plain_and_compiled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered function is plain by default, compiled on request, and restorable."""
    monkeypatch.setattr(_compilation, "_ON_REQUEST_FUNCTIONS", [])
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: tmp_path / "cache")
    plain = _scaled_sum
    assert _compilation.compiled_on_request(plain) is plain
    values = np.arange(5, dtype=np.int64)

    _compilation.set_on_request_functions_compiled(True)
    compiled = globals()["_scaled_sum"]
    try:
        assert isinstance(compiled, numba.core.registry.CPUDispatcher)
        assert compiled(values, 3) == plain(values, 3) == 30

        # Switching back, and on again, reuses the function that was already compiled.
        _compilation.set_on_request_functions_compiled(False)
        assert globals()["_scaled_sum"] is plain
        _compilation.set_on_request_functions_compiled(True)
        assert globals()["_scaled_sum"] is compiled
    finally:
        _compilation.set_on_request_functions_compiled(False)
    assert globals()["_scaled_sum"] is plain

    # The compiled code is cached in the directory that always-compiled functions use.
    cache_path = compiled.stats.cache_path
    assert cache_path is not None and Path(cache_path).is_relative_to(tmp_path / "cache")


def test_always_compiled_functions_are_cached_in_the_chosen_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: tmp_path / "cache")
    previous = _compilation._numba_config.CACHE_DIR
    compiled = _compilation.always_compiled(_add_one)
    assert _compilation._numba_config.CACHE_DIR == previous
    cache_path = compiled.stats.cache_path
    assert cache_path is not None and Path(cache_path).is_relative_to(tmp_path / "cache")
    assert compiled(1) == _add_one(1) == 2


def test_inlined_functions_are_cached_and_their_compiled_callers_include_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: tmp_path / "cache")
    inlined = _compilation.always_compiled(inline=True)(_add_one)
    cache_path = inlined.stats.cache_path
    assert cache_path is not None and Path(cache_path).is_relative_to(tmp_path / "cache")
    caller = numba.njit(lambda value: inlined(value) * 2)
    assert caller(1) == 4
    assert not any("_add_one" in code for code in caller.inspect_llvm().values())


@pytest.mark.parametrize("cached", [True, False])
def test_functions_can_be_compiled_without_the_global_interpreter_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    """Numba compiles a function with ``nogil=True`` to release the lock, cached on disk or not."""
    directory = tmp_path / "cache" if cached else None
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: directory)
    released = _compilation.always_compiled(nogil=True)(_add_one)
    assert (released.stats.cache_path is not None) == cached
    assert released.targetoptions["nogil"] is True
    assert released(1) == 2
    assert not _compilation.always_compiled(_add_one).targetoptions.get("nogil", False)


def test_the_source_hash_covers_every_source_file_but_no_tests(tmp_path: Path) -> None:
    assert _compilation._get_source_hash(tmp_path) is None
    (tmp_path / "source.py").write_text("one")
    first = _compilation._get_source_hash(tmp_path)
    assert first is not None and _compilation._get_source_hash(tmp_path) == first

    (tmp_path / "source_test.py").write_text("tests do not change the compiled code")
    (tmp_path / "conftest.py").write_text("neither do test fixtures")
    assert _compilation._get_source_hash(tmp_path) == first

    (tmp_path / "source.py").write_text("two")
    changed = _compilation._get_source_hash(tmp_path)
    (tmp_path / "package").mkdir()
    (tmp_path / "package" / "other.py").write_text("a file of a subpackage")
    assert len({first, changed, _compilation._get_source_hash(tmp_path)}) == 3


def test_the_source_hash_skips_entries_that_are_not_imported(tmp_path: Path) -> None:
    """Such as the lock files that editors make beside modified files, as in ``.#source.py``."""
    (tmp_path / "source.py").write_text("one")
    expected = _compilation._get_source_hash(tmp_path)
    (tmp_path / ".#source.py").write_text("a hidden file")
    (tmp_path / "directory.py").mkdir()
    assert _compilation._get_source_hash(tmp_path) == expected


def test_there_is_no_cache_directory_if_the_source_files_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "source.py").write_text("one")

    def refuse(path: Path) -> bytes:
        raise PermissionError("unreadable")

    monkeypatch.setattr(Path, "read_bytes", refuse)
    with pytest.warns(RuntimeWarning, match="cannot be read.*reinstall qLDPC"):
        assert _compilation._get_cache_directory(tmp_path) is None


def test_the_cache_directory_is_named_by_the_source_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is in ``NUMBA_CACHE_DIR`` if that is set, and otherwise in the user cache directory."""
    package = tmp_path / "package"
    package.mkdir()
    (package / "source.py").write_text("one")
    name = f"qldpc-{_compilation._get_source_hash(package)}"

    monkeypatch.setattr(_compilation._numba_config, "CACHE_DIR", str(tmp_path / "numba"))
    assert _compilation._get_cache_directory(package) == tmp_path / "numba" / name

    monkeypatch.setattr(_compilation._numba_config, "CACHE_DIR", "")
    monkeypatch.setattr(platformdirs, "user_cache_dir", lambda: str(tmp_path / "user"))
    assert _compilation._get_cache_directory(package) == tmp_path / "user/qldpc/numba" / name


def test_outdated_cache_directories_unused_for_a_week_are_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Old directories of the same package directory, or of an unknown or missing one, are deleted.

    The directory in use is marked as used, so that its age restarts.
    """
    package = tmp_path / "package"
    package.mkdir()
    (package / "source.py").write_text("one")
    source_hash = _compilation._get_source_hash(package)
    assert source_hash is not None
    base = tmp_path / "numba"
    monkeypatch.setattr(_compilation._numba_config, "CACHE_DIR", str(base))

    def name(digit: str) -> str:
        return f"qldpc-{digit * len(source_hash)}"

    in_use = base / f"qldpc-{source_hash}"
    outdated, recent, elsewhere, vanished, unknown, undecodable, null = (
        base / name(digit) for digit in "0123456"
    )
    other = base / f"qldpc-tools_{'0' * 40}"  # where numba caches code from a folder "qldpc-tools"
    day = 24 * 60 * 60
    now = time.time()
    for directory, marker, age in [
        (in_use, str(package.resolve()).encode(), 8),
        (outdated, str(package.resolve()).encode(), 8),
        (recent, str(package.resolve()).encode(), 6),
        (elsewhere, str(tmp_path.resolve()).encode(), 8),
        (vanished, str(tmp_path.resolve() / "deleted_checkout").encode(), 8),
        (unknown, None, 8),
        (undecodable, b"\xff", 8),
        (null, b"/\x00", 8),  # a path with a NUL byte, which os.stat rejects
        (other, str(package.resolve()).encode(), 8),
    ]:
        (directory / "contents").mkdir(parents=True)
        if marker is not None:
            (directory / _compilation._SOURCE_MARKER).write_bytes(marker)
        os.utime(directory, (now - age * day, now - age * day))

    assert _compilation._get_cache_directory(package) == in_use
    kept = {in_use, recent, elsewhere, other}
    assert {path.name for path in base.iterdir() if path.is_dir()} == {path.name for path in kept}
    assert in_use.stat().st_mtime > now - day


def test_importing_qldpc_deletes_outdated_cache_directories(tmp_path: Path) -> None:
    """A fresh interpreter that imports qLDPC deletes an outdated directory of its compiled code.

    It keeps the directory if compilation is disabled.
    """
    outdated = tmp_path / f"qldpc-{'0' * _compilation._HASH_LENGTH}"
    _make_outdated_directory(outdated, str(_compilation._PACKAGE_DIRECTORY.resolve()))
    run_python(
        "import qldpc",
        env={"NUMBA_CACHE_DIR": str(tmp_path), _compilation.DISABLE_COMPILATION_VARIABLE: "1"},
    )
    assert outdated.exists()
    run_python("import qldpc", env={"NUMBA_CACHE_DIR": str(tmp_path), "NUMBA_DISABLE_JIT": "0"})
    assert not outdated.exists()


def test_cache_directories_are_scanned_at_most_once_a_day(tmp_path: Path) -> None:
    """Even after a change to the source files, but separately for each package directory."""
    # Make two package directories and two cache directories of compiled code.
    package, other_package = tmp_path / "package", tmp_path / "other_package"
    package.mkdir()
    other_package.mkdir()
    base = tmp_path / "numba"
    first, second = (base / f"qldpc-{digit * _compilation._HASH_LENGTH}" for digit in "01")
    first.mkdir(parents=True)
    second.mkdir()

    # A package directory is scanned again only after a day, even from a new cache directory, but a
    # different package directory is scanned right away.
    assert _scan_deletes_outdated_directory(first, package, "a")
    assert not _scan_deletes_outdated_directory(second, package, "b")
    assert _scan_deletes_outdated_directory(second, other_package, "c")
    _age_files(base, 2 * 24 * 60 * 60)
    assert _scan_deletes_outdated_directory(second, package, "d")


def test_a_cache_directory_whose_marked_path_cannot_be_checked_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such as one whose marker names a path that this process may not search."""
    base = tmp_path / "numba"
    in_use = base / f"qldpc-{'0' * _compilation._HASH_LENGTH}"
    in_use.mkdir(parents=True)
    marked = str(tmp_path / "private" / "checkout")
    outdated = base / f"qldpc-{'1' * _compilation._HASH_LENGTH}"
    _make_outdated_directory(outdated, marked)
    stat = os.stat

    def fail_for_marked(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if os.fspath(path) == marked:
            raise PermissionError("not searchable")
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", fail_for_marked)
    _compilation._delete_outdated_cache_directories(in_use, tmp_path)
    assert outdated.exists()


def test_a_new_cache_directory_names_its_package_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "source.py").write_text("one")
    monkeypatch.setattr(_compilation._numba_config, "CACHE_DIR", str(tmp_path / "numba"))
    directory = _compilation._get_cache_directory(tmp_path)
    assert directory is not None
    assert _compilation._read_source_marker(directory) == str(tmp_path.resolve())


def test_errors_while_deleting_outdated_cache_directories_are_ignored(tmp_path: Path) -> None:
    """For example, another process may have deleted the directory meanwhile."""
    _compilation._delete_outdated_cache_directories(tmp_path / "missing" / "qldpc-0", tmp_path)


def test_a_package_path_that_utf8_cannot_encode_is_ignored(tmp_path: Path) -> None:
    """Marking and scanning for such a package directory raise no error, such as on Linux."""
    in_use = tmp_path / "numba" / f"qldpc-{'0' * _compilation._HASH_LENGTH}"
    in_use.mkdir(parents=True)
    _compilation._delete_outdated_cache_directories(in_use, tmp_path / "\udcff")


def test_there_is_no_cache_directory_without_source_files(tmp_path: Path) -> None:
    with pytest.warns(RuntimeWarning, match="no source files.*with its .py source files"):
        assert _compilation._get_cache_directory(tmp_path) is None


def test_an_unwritable_cache_directory_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "source.py").write_text("one")
    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("a file, so that no directory can be made inside it")
    monkeypatch.setattr(_compilation._numba_config, "CACHE_DIR", str(not_a_directory))
    with pytest.warns(RuntimeWarning, match="cannot be written.*NUMBA_CACHE_DIR"):
        assert _compilation._get_cache_directory(tmp_path) is None


def test_a_read_only_cache_directory_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Numba would move on to other cache locations, or fail if there were none."""
    (tmp_path / "source.py").write_text("one")
    monkeypatch.setattr(_compilation._numba_config, "CACHE_DIR", str(tmp_path / "numba"))

    # The directory exists, but the system refuses to create files in it.
    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError("read-only")

    monkeypatch.setattr(_compilation.tempfile, "TemporaryFile", refuse)
    with pytest.warns(RuntimeWarning, match="cannot be written.*NUMBA_CACHE_DIR"):
        assert _compilation._get_cache_directory(tmp_path) is None


def test_functions_are_not_cached_without_a_cache_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: None)
    compiled = _compilation.always_compiled(_add_one)
    assert compiled.stats.cache_path is None
    assert compiled(1) == 2


def test_a_function_is_not_cached_if_numba_does_not_use_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Numba moves on to its other cache locations, where outdated code could be loaded."""
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: tmp_path / "cache")
    njit = numba.njit

    def cache_elsewhere(*, cache: bool = False, **options: Any) -> object:
        if cache:
            elsewhere = types.SimpleNamespace(cache_path=str(tmp_path / "elsewhere"))
            return lambda function: types.SimpleNamespace(stats=elsewhere)
        return njit(**options)

    monkeypatch.setattr(_compilation.numba, "njit", cache_elsewhere)
    with pytest.warns(RuntimeWarning, match="numba does not use.*NUMBA_CACHE_DIR"):
        compiled = _compilation.always_compiled(_add_one)
    assert compiled.stats.cache_path is None
    assert compiled(1) == 2


def test_versions_compiled_at_the_same_time_are_loaded_only_for_their_argument_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A version compiled for some argument types is never loaded for others.

    TEMPORARY until numba loads a data file only if its own version saved it for the key that it
    loads (numba/numba#10862): see numba_workarounds.md#sec-foreign-data-files.

    Without the check of keys, a later process here would run code compiled for F-ordered arrays on
    a C-ordered array and return a wrong entry.  Each new dispatcher stands for a process, and
    replacing the index file stages the order of the writes.
    """
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: tmp_path / "cache")
    matrix = np.array([[0, 1], [2, 3]], dtype=np.uint8)

    # Two processes read the empty index before either writes it.  The first compiles for C-ordered
    # arrays, and the second for F-ordered arrays.  The second writes the data file last, and the
    # first writes the index last.
    assert _compilation.always_compiled(_get_top_right_entry)(matrix) == 1
    (index,) = (tmp_path / "cache").rglob("*.nbi")
    first_index = index.read_bytes()
    index.unlink()
    assert _compilation.always_compiled(_get_top_right_entry)(np.asfortranarray(matrix)) == 1
    index.write_bytes(first_index)

    # A later process compiles for C-ordered arrays again, and saves that code in place of the
    # other, which the process after it loads.
    later_process = _compilation.always_compiled(_get_top_right_entry)
    assert later_process(matrix) == _get_top_right_entry(matrix) == 1
    assert later_process.stats.cache_misses
    next_process = _compilation.always_compiled(_get_top_right_entry)
    assert next_process(matrix) == 1
    assert next_process.stats.cache_hits


@pytest.mark.parametrize("missing_module", [False, True], ids=["loadable", "missing_module"])
def test_code_saved_by_another_version_of_numba_is_compiled_again(
    missing_module: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Code that another version of numba saved for the same key is compiled again, not loaded.

    TEMPORARY until numba loads a data file only if its own version saved it for the key that it
    loads (numba/numba#10862): see numba_workarounds.md#sec-foreign-data-files.

    In one case, this version can unpickle the code.  In the other, the code refers to a module that
    this version lacks, as code that numba 0.61.2 saved does for numba 0.67.0.
    """
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: tmp_path / "cache")

    # A process with another version of numba writes the data file last, and a process with this
    # version writes the index last.
    assert _compilation.always_compiled(_add_one)(1) == 2
    (index,) = (tmp_path / "cache").rglob("*.nbi")
    first_index = index.read_bytes()
    with monkeypatch.context() as other_numba:
        other_numba.setattr(numba, "__version__", "other")
        assert _compilation.always_compiled(_add_one)(1) == 2
    if missing_module:
        # A pickle that refers to the global ``name`` of a module that does not exist.
        (data_file,) = (tmp_path / "cache").rglob("*.nbc")
        data_file.write_bytes(pickle.dumps(("other", b"cno_such_module\nname\n.")))
    index.write_bytes(first_index)

    # A later process with this version compiles again.
    later_process = _compilation.always_compiled(_add_one)
    assert later_process(1) == 2
    assert later_process.stats.cache_misses


def test_a_function_is_not_cached_if_numba_reads_its_files_through_another_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """qLDPC caches only through a cache-file object exactly of the class that qLDPC extends.

    TEMPORARY until numba loads a data file only if its own version saved it for the key that it
    loads (numba/numba#10862): see numba_workarounds.md#sec-foreign-data-files.

    Here ``object`` stands for the class that qLDPC extends, so numba's cache-file object is of a
    subclass of it.
    """
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: tmp_path / "cache")
    monkeypatch.setattr(_compilation, "caching", types.SimpleNamespace(IndexDataCacheFile=object))
    with pytest.warns(RuntimeWarning, match="class that qLDPC extends.*earlier version"):
        compiled = _compilation.always_compiled(_add_one)
    assert compiled.stats.cache_path is None
    assert compiled(1) == 2


@pytest.mark.parametrize(
    "fork",
    [False, pytest.param(True, marks=pytest.mark.skipif(not hasattr(os, "fork"), reason=""))],
)
def test_code_compiled_in_different_processes_has_distinct_names(fork: bool) -> None:
    """Check the workaround for a numba bug that gives different code the same name.

    TEMPORARY until numba fixes numba/numba#11016: see numba_workarounds.md#sec-name-clashes.
    """
    code = _PRINT_SYMBOL_NAMES + (_IN_PARENT_AND_FORKED_CHILD if fork else "print_names()\n")
    outputs = run_python(code).splitlines() if fork else [run_python(code), run_python(code)]
    first, second = (set(output.split()) for output in outputs)
    assert first and second and not first & second


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_compiled_versions_are_used_in_forked_processes_but_not_in_fresh_ones() -> None:
    """A process forked after the switch to compiled versions uses them, and a fresh one does not.

    So ``compile_search_setup`` reaches the workers of a pool that forks them after the call, but
    not those of a pool that spawns them.
    """
    environment = {"NUMBA_DISABLE_JIT": "0"}
    child_output = run_python(_SWITCH_THEN_PRINT_IN_FORKED_CHILD, env=environment)
    assert child_output.strip() == "CPUDispatcher"
    assert run_python(_PRINT_TYPE_OF_ON_REQUEST_FUNCTION, env=environment).strip() == "function"


# TEMPORARY until numba fixes numba/numba#11016: see numba_workarounds.md#sec-name-clashes.
def test_compiled_code_is_not_cached_without_the_workaround_for_a_numba_bug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as other_numba:
        other_numba.setattr(numba.core.bytecode.FunctionIdentity, "_unique_ids", None)
        clashes_avoided = _compilation._work_around_numba_name_clashes()
    assert not clashes_avoided
    monkeypatch.setattr(_compilation, "_NUMBA_NAME_CLASHES_AVOIDED", clashes_avoided)
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: tmp_path / "cache")
    with pytest.warns(RuntimeWarning, match="workaround for a numba bug.*earlier version"):
        compiled = _compilation.always_compiled(_add_one)
    assert compiled.stats.cache_path is None
    assert compiled(1) == 2


@pytest.mark.parametrize("switch", ["qldpc", "numba"])
def test_functions_run_as_plain_python_if_compilation_is_disabled(
    switch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Either qLDPC's switch or numba's leaves functions of both kinds as they are.

    qLDPC never looks up its directory of compiled code, so it neither uses nor cleans up its
    directories.
    """
    monkeypatch.setattr(
        _compilation,
        "_get_cache_directory",
        lambda package: pytest.fail("looked up the cache directory"),
    )
    if switch == "qldpc":
        monkeypatch.setattr(_compilation, "_DISABLED_BY_VARIABLE", True)
    else:
        monkeypatch.setattr(_compilation._numba_config, "DISABLE_JIT", 1)
    assert _compilation.always_compiled(_add_one) is _add_one
    assert _compilation.always_compiled(inline=True)(_add_one) is _add_one

    monkeypatch.setattr(_compilation, "_ON_REQUEST_FUNCTIONS", [])
    plain = _compilation.compiled_on_request(_scaled_sum)
    try:
        _compilation.set_on_request_functions_compiled(True)
        assert globals()["_scaled_sum"] is plain
    finally:
        _compilation.set_on_request_functions_compiled(False)


def test_the_environment_variable_disables_compilation(monkeypatch: pytest.MonkeyPatch) -> None:
    """``QLDPC_DISABLE_COMPILATION`` disables compilation if it is 1 when qLDPC is imported.

    The interpreters that ``run_python`` starts do not inherit it, so they compile as a user's does.
    """
    code = "from qldpc import _binary\nprint(type(_binary.pack_bits).__name__)"
    monkeypatch.setenv("QLDPC_DISABLE_COMPILATION", "1")
    assert run_python(code).strip() == "CPUDispatcher"
    assert run_python(code, env={"QLDPC_DISABLE_COMPILATION": "0"}).strip() == "CPUDispatcher"
    assert run_python(code, env={"QLDPC_DISABLE_COMPILATION": "1"}).strip() == "function"


def test_a_later_process_loads_compiled_code_until_a_callee_changes(tmp_path: Path) -> None:
    """A later process loads a compiled caller, and compiles it again after its callee changes.

    Numba's own cache would serve the outdated caller, since it checks only the caller's own file.

    If qLDPC cannot cache, the first process fails with qLDPC's warning, which gives the reason,
    since the processes turn that warning into an error.  If the second process compiles the caller
    again, numba did not save the caller or did not find it.  For example, numba's cache key may now
    include something that differs between processes, such as numba's count of compiled functions,
    which qLDPC starts at random in each process.  If the last process loads the caller, the hash
    that names the cache directory has missed the change to the callee.
    """
    package = tmp_path / "package"
    (package / "other").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "other" / "__init__.py").write_text("")
    (package / "caller.py").write_text(_CALLER)
    code = f"""
import pathlib, sys
from qldpc import _compilation
_compilation._PACKAGE_DIRECTORY = pathlib.Path({str(package)!r})
sys.path.insert(0, {str(tmp_path)!r})
from package import caller
value = caller.add_to(1)
stats = caller.add_to.stats
print(value, sum(stats.cache_hits.values()), sum(stats.cache_misses.values()))
"""
    results = []
    environment = {"NUMBA_CACHE_DIR": str(tmp_path / "cache")}
    for increment in (1, 1, 10):
        (package / "other" / "callee.py").write_text(_CALLEE.format(increment=increment))
        output = run_python(code, "-W", "error:qLDPC cannot cache:RuntimeWarning", env=environment)
        results.append(output.split())
    assert results == [["2", "0", "1"], ["2", "1", "0"], ["11", "0", "1"]]


def test_compiled_module_tests_are_those_of_modules_with_compiled_functions(
    pytestconfig: pytest.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--compiled-module-tests`` collects just the test files of modules with compiled functions.

    An independent program imports every module of qLDPC, and lists those that hold compiled
    functions of their own or register compiled-on-request functions.  The selection counts only
    functions with ``always_compiled`` or ``compiled_on_request``.  So this fails if a module's only
    compiled functions have neither, such as functions compiled by a module-level ``numba.njit``
    call, since the selection would then skip its test file.
    """
    # Every test file of qLDPC is collected if and only if the program lists its module.
    compiled_modules = run_python(_FIND_COMPILED_MODULES).split()
    assert "qldpc._binary" in compiled_modules
    package = Path(qldpc.__file__).parent
    monkeypatch.setattr(pytestconfig.option, "compiled_module_tests", True)
    for test_file in package.rglob("*_test.py"):
        module = ".".join(("qldpc", *test_file.relative_to(package).with_suffix("").parts))
        ignored = module.removesuffix("_test") not in compiled_modules
        assert conftest.pytest_ignore_collect(test_file, pytestconfig) is (
            True if ignored else None
        )

    # Directories are never skipped, and nothing is skipped without the option.
    assert conftest.pytest_ignore_collect(package / "codes", pytestconfig) is None
    monkeypatch.setattr(pytestconfig.option, "compiled_module_tests", False)
    assert conftest.pytest_ignore_collect(package / "codes/common_test.py", pytestconfig) is None

    # The decorators count however they are imported, but a function with their name does not.
    functions = conftest.get_compiled_functions(ast.parse(_DECORATED_SOURCE))
    assert {name: [function.name for function in found] for name, found in functions.items()} == {
        "always_compiled": ["bare", "qualified"],
        "compiled_on_request": ["aliased"],
    }


def test_the_compile_search_setup_option_switches_on_before_each_test_and_compiles_on_first_call(
    request: pytest.FixtureRequest,
    pytestconfig: pytest.Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``--compile-search-setup``, the set-up code of searches is compiled when first called.

    Before each test, the compiled-on-request functions are switched to their compiled versions,
    which compile nothing up front.  Without the option, nothing is switched.  Neither way calls
    ``compile_search_setup``.
    """
    calls: list[None] = []
    monkeypatch.setattr(qldpc.codes.distance, "compile_search_setup", lambda: calls.append(None))
    monkeypatch.setattr(_compilation, "_ON_REQUEST_FUNCTIONS", [])
    monkeypatch.setattr(_compilation, "_get_cache_directory", lambda package: tmp_path / "cache")
    plain = _compilation.compiled_on_request(_scaled_sum)

    # Without the option, nothing is switched.
    monkeypatch.setattr(pytestconfig.option, "compile_search_setup", False)
    conftest.pytest_runtest_setup(request.node)
    assert globals()["_scaled_sum"] is plain

    # Two tests in a row, each of which switches the functions back to plain Python.
    monkeypatch.setattr(pytestconfig.option, "compile_search_setup", True)
    try:
        for _ in range(2):
            conftest.pytest_runtest_setup(request.node)
            compiled = globals()["_scaled_sum"]
            assert isinstance(compiled, numba.core.registry.CPUDispatcher)
            assert not compiled.signatures
            _compilation.set_on_request_functions_compiled(False)
            assert globals()["_scaled_sum"] is plain
    finally:
        _compilation.set_on_request_functions_compiled(False)
    assert not calls


@pytest.mark.parametrize(
    "switch, option", [("qldpc", "compiled_module_tests"), ("numba", "compile_search_setup")]
)
def test_options_of_compiled_runs_are_refused_while_compilation_is_disabled(
    switch: str, option: str, pytestconfig: pytest.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each option is refused while either switch disables compilation, and accepted otherwise.

    Each case pairs one option with one switch, so that dropping the check of any one option or
    switch fails a case.
    """
    monkeypatch.setattr(pytestconfig.option, "compiled_module_tests", False)
    monkeypatch.setattr(pytestconfig.option, "compile_search_setup", False)
    monkeypatch.setattr(pytestconfig.option, option, True)
    conftest.pytest_configure(pytestconfig)
    if switch == "qldpc":
        monkeypatch.setattr(_compilation, "_DISABLED_BY_VARIABLE", True)
    else:
        monkeypatch.setattr(_compilation._numba_config, "DISABLE_JIT", True)
    with pytest.raises(pytest.UsageError) as error:
        conftest.pytest_configure(pytestconfig)
    names = ("compiled_module_tests", "compile_search_setup")
    named = [f"--{name.replace('_', '-')}" in str(error.value) for name in names]
    assert named == [name == option for name in names]

    # Without the options, disabled compilation is accepted.
    monkeypatch.setattr(pytestconfig.option, option, False)
    conftest.pytest_configure(pytestconfig)


# A program that prints the modules that hold compiled functions of their own or register
# compiled-on-request functions.  It first imports every module of qLDPC other than tests, which
# defines or registers every compiled function.
_FIND_COMPILED_MODULES = """
import importlib, pkgutil, sys
import numba
import qldpc
from qldpc import _compilation

for info in pkgutil.walk_packages(qldpc.__path__, "qldpc."):
    if not info.name.endswith(("_test", "conftest")):
        importlib.import_module(info.name)
modules = {item.namespace["__name__"] for item in _compilation._ON_REQUEST_FUNCTIONS}
for name, module in list(sys.modules.items()):
    if module is None or not name.startswith("qldpc."):
        continue
    for value in vars(module).values():
        is_dispatcher = isinstance(value, numba.core.registry.CPUDispatcher)
        if is_dispatcher and value.py_func.__module__ == name:
            modules.add(name)
print(*sorted(modules))
"""

# A module whose functions ``bare`` and ``qualified`` are always compiled, and ``aliased`` is
# compiled on request, beside two functions that are neither.  Each name says how its decorator is
# written.
_DECORATED_SOURCE = """
import functools
from qldpc import _compilation
from qldpc._compilation import always_compiled, compiled_on_request as on_request

@always_compiled
def bare(): ...

@_compilation.always_compiled(inline=True)
def qualified(): ...

@on_request
def aliased(): ...

@functools.cache
def always_compiled(): ...

def undecorated(): ...
"""

_CALLEE = """
import numba

@numba.njit
def increment(value):
    return value + {increment}
"""

_CALLER = """
from qldpc._compilation import always_compiled
from .other.callee import increment

@always_compiled
def add_to(value):
    return increment(value)
"""

# TEMPORARY until numba fixes numba/numba#11016: see numba_workarounds.md#sec-name-clashes.
# A program whose ``print_names`` compiles a function that sorts, and prints the names in its code
# that hold numba's count of compiled functions, in tags such as ``B5v5006``.
_PRINT_SYMBOL_NAMES = """
import os, re
import numba
import numpy as np
import qldpc

def print_names():
    sort = numba.njit(lambda values: np.sort(values))
    sort(np.arange(3))
    (code,) = sort.inspect_llvm().values()
    names = re.findall(r'define [^@]*@"?([^"(]+)', code)
    print(*{name for name in names if re.search("B[0-9]+v[0-9]+", name)}, flush=True)
"""

# TEMPORARY until numba fixes numba/numba#11016: see numba_workarounds.md#sec-name-clashes.
_IN_PARENT_AND_FORKED_CHILD = """
if os.fork() == 0:
    print_names()
    os._exit(0)
assert os.wait()[1] == 0
print_names()
"""

# Programs that print the type of a compiled-on-request function: in a fresh interpreter, and in a
# process forked after the switch to compiled versions.
_PRINT_TYPE_OF_ON_REQUEST_FUNCTION = """
from qldpc.codes.distance._information_sets import basis_families
print(type(basis_families.prune_family).__name__)
"""
_SWITCH_THEN_PRINT_IN_FORKED_CHILD = """
import os
from qldpc import _compilation
from qldpc.codes.distance._information_sets import basis_families
_compilation.set_on_request_functions_compiled(True)
if os.fork() == 0:
    print(type(basis_families.prune_family).__name__, flush=True)
    os._exit(0)
assert os.wait()[1] == 0
"""


def _scaled_sum(values: npt.NDArray[np.int64], scale: int) -> int:
    total = 0
    for value in values:
        total += scale * value
    return total


def _add_one(value: int) -> int:
    return value + 1


# TEMPORARY until numba loads a data file only if its own version saved it for the key that it loads
# (numba/numba#10862): see numba_workarounds.md#sec-foreign-data-files.
def _get_top_right_entry(matrix: npt.NDArray[np.uint8]) -> int:
    return matrix[0, -1]


def _scan_deletes_outdated_directory(directory: Path, package: Path, digit: str) -> bool:
    """Whether marking a directory as used deletes an old directory of the package beside it."""
    outdated = directory.parent / f"qldpc-{digit * _compilation._HASH_LENGTH}"
    _make_outdated_directory(outdated, str(package.resolve()))
    _compilation._delete_outdated_cache_directories(directory, package)
    return not outdated.exists()


def _make_outdated_directory(directory: Path, marker: str) -> None:
    """Make a directory of compiled code with a marker, last modified 8 days ago."""
    directory.mkdir()
    (directory / _compilation._SOURCE_MARKER).write_text(marker)
    eight_days_ago = time.time() - 8 * 24 * 60 * 60
    os.utime(directory, (eight_days_ago, eight_days_ago))


def _age_files(directory: Path, seconds: float) -> None:
    """Set the modification time of the files in a directory to some seconds ago."""
    for path in directory.iterdir():
        if path.is_file():
            os.utime(path, (time.time() - seconds, time.time() - seconds))
