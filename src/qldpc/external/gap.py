# SPDX-License-Identifier: Apache-2.0

"""Module for communicating with the GAP computer algebra system.

See https://www.gap-system.org.

qLDPC runs GAP in process through ``passagemath-gap`` when that package is installed.  Otherwise,
qLDPC runs GAP as a separate program.  It also does so after :func:`require_package` fails to
install a GAP package through ``passagemath-gap`` and the package is available to the separate
program, either already or after qLDPC installs it there, until the Python session ends or
:func:`clear_cache` is called.  If qLDPC can run GAP in neither way, :func:`get_output` offers a
manual fallback, in which the user copies GAP code into a GAP session and pastes GAP's output back.

qLDPC starts the separate program with a *launch command*: the value of the environment variable
``QLDPC_GAP_COMMAND``, or ``gap`` if that variable is unset or blank.  For example, to use a GAP
executable that is not on ``PATH``, set ``QLDPC_GAP_COMMAND`` to the executable's full path.  If the
path contains spaces, the value of ``QLDPC_GAP_COMMAND`` must itself contain double quotes around
the path.  If your shell removes double quotes, as bash does, quote or escape them.  In a running
Python session, call :func:`clear_cache` after changing ``QLDPC_GAP_COMMAND``.

qLDPC splits the launch command into arguments at whitespace outside double quotes, and removes the
double quotes.  Backslashes have no special meaning, so Windows paths need no escaping.  An
unmatched double quote raises a ``ValueError``.

qLDPC runs the launch command as a new process, directly rather than through a shell, and appends
options for GAP to its arguments.  If the launch command starts a wrapper, such as a script, rather
than GAP itself, the wrapper must pass the options that qLDPC appends on to GAP.  For example, the
script ``gap.bat`` of GAP's Windows installer ignores its arguments, so it cannot be a launch
command.  Two of these options have further requirements:

* ``-l ;DIR`` adds the directory ``DIR``, in qLDPC's user cache directory, to GAP's root
  directories, and GAP looks for packages in the ``pkg`` subdirectories of its root directories.
  qLDPC installs missing GAP packages in ``DIR/pkg``.  qLDPC writes ``DIR`` as a path on the system
  where Python runs, so GAP finds these packages only if it can open that path as written.  For
  example, if Python runs on Windows, GAP in the Windows Subsystem for Linux cannot open a Windows
  path, such as one that starts with ``C:``.
* ``-c CODE`` gives GAP the code to run.  Calls to :func:`get_output` with ``use_pipe=True``, such
  as those that bound distances with QDistRnd, instead send the code to the standard input of the
  process, so a wrapper must also pass its standard input on to GAP.

qLDPC reads GAP's results from the standard output of the process, and raises a :class:`GAPError` if
the process exits with a nonzero code or writes anything to standard error.  So a wrapper must write
nothing of its own to either stream.
"""

from __future__ import annotations

import functools
import importlib
import os
import re
import shlex
import subprocess
from collections.abc import Callable, Sequence
from typing import Protocol

import pyperclip

import qldpc.cache


class GAPError(ValueError):
    """GAP reported an error while evaluating commands."""


class _LibGap(Protocol):
    """Subset of the optional ``passagemath-gap`` API used by qLDPC."""

    def eval(self, command: str) -> object:
        """Evaluate a GAP expression."""

    def function_factory(self, function_name: str) -> Callable[..., object]:
        """Return a callable GAP function."""


_COMMAND_VARIABLE = "QLDPC_GAP_COMMAND"

_libgap_packages: dict[str, tuple[str, str | None]] = {}
_subprocess_packages: set[str] = set()

# PassageMath retains warnings from successful evaluations in its error stream.
_RESET_LIBGAP_ERROR_OUTPUT = """CallFuncList(function()
    CloseStream(ERROR_OUTPUT);
    MakeReadWriteGlobal("ERROR_OUTPUT");
    libgap_errout := "";
    ERROR_OUTPUT := OutputTextString(libgap_errout, false);
    MakeReadOnlyGlobal("ERROR_OUTPUT");
end, [])"""


####################################################################################################
# calling GAP


@functools.cache
def is_callable() -> bool:
    """Can we call GAP 4, in process through libgap or as a separate program?

    Unlike :func:`is_installed`, this check never prompts for input, so it is safe to use for
    automatic backend selection and fallbacks.  If ``passagemath-gap`` is not available, it raises a
    ``ValueError`` when it cannot parse ``QLDPC_GAP_COMMAND``.
    """
    return _get_libgap() is not None or _is_gap_executable()


@functools.cache
def is_installed() -> bool:
    """Is GAP 4 available?

    When GAP can run neither through libgap nor as a separate program, this function prompts on
    standard input, so it blocks in a non-interactive context (and raises ``EOFError`` if standard
    input is closed).  It then returns True if the user agrees to copy GAP code and output between
    Python and GAP manually.  Use :func:`is_callable` for a check that never prompts.  If
    ``passagemath-gap`` is not available, this function raises a ``ValueError`` when it cannot parse
    ``QLDPC_GAP_COMMAND``.
    """
    if is_callable():
        return True
    print(
        "GAP 4 cannot be called: passagemath-gap is not available, and this launch command does not"
        " run GAP 4:"
    )
    print(f"    {_get_command_line()}")
    print(f"To change this launch command, set {_COMMAND_VARIABLE}; see help(qldpc.external.gap).")
    print("Can you manually copy/paste GAP code and output between here and GAP? [y/N]")
    answer = input().lower()
    return answer == "y" or answer == "yes"


def get_output(*commands: str, use_pipe: bool = False) -> str:
    """Get the output from the given GAP commands.

    When ``passagemath-gap`` is installed, this function evaluates commands through its in-process
    libgap binding.  Otherwise, when GAP is callable, it runs the commands in GAP as a separate
    program, which it starts as the module docstring describes.  Finally, it falls back to a manual
    workflow that prints the commands, copies them to the system clipboard, and reads the pasted
    output from standard input (blocking, and raising ``EOFError`` if standard input is closed),
    caching the result to disk.  Once :func:`require_package` has fallen back from libgap to the
    separate program, every later call uses that program until :func:`clear_cache` is called.

    Raises:
        FileNotFoundError: If GAP 4 cannot run, and the user declines to copy GAP code and output
            manually.
        GAPError: If GAP reports an error: through libgap, or with a nonzero exit code or output on
            standard error from the separate program.
        ValueError: If GAP must run as a separate program, but ``QLDPC_GAP_COMMAND`` cannot be
            parsed.
    """
    if not is_installed():
        raise FileNotFoundError("GAP 4 is required to proceed, but is not installed")

    if not _subprocess_packages and (libgap := _get_libgap()) is not None:
        return _get_output_libgap(commands, libgap)

    if is_callable():
        return _get_output_subprocess(commands, use_pipe)

    command = " ".join(commands)
    print("Run the following command in GAP:")
    print()
    print(command)
    print()

    cache_name = "gap_output"
    cache = qldpc.cache.get_disk_cache(cache_name)

    if output := cache.get(command, None):
        print("NOTICE: GAP command and output found in the local cache.  Retrieved output:")
        print("=" * 80)
        print(output)
        print("=" * 80)
        print()
        print(
            "If you think that the cached result is incorrect, you can remove it from the cache"
            " by running the following commands:\n"
            f'\nimport qldpc\nqldpc.cache.clear_entry("{cache_name}", """{command}""")\n'
        )
        return output

    print("===============================================================================")
    print("NOTE:")
    try:
        pyperclip.copy(command)
        print("The above command has been copied to your system clipboard.")
        print("You can paste the command into GAP with ctrl+v or cmd+v.")
    except pyperclip.PyperclipException:  # pragma: no cover
        print("Failed to automatically copy the above command into your system clipboard.")
        print("See https://pyperclip.readthedocs.io/en/latest/index.html#not-implemented-error")
        print("Manually copy/paste the above command into GAP.")
    print("In turn, copy the resulting output from GAP and paste it here to continue.")
    print("Type an empty line (hit Enter twice) to finish.")
    print("===============================================================================")
    print()

    # read in GAP output
    lines = []
    while line := input():
        lines.append(line)
    output = "\n".join(lines)

    # save output to cache and return
    cache[command] = output
    return output


@functools.cache
def require_package(name: str, repo: str | None = None) -> bool:
    """Enforce the installation of a GAP package.

    With the direct libgap backend, this checks the package through GAP.  A missing package prompts
    on standard input and, with the user's consent, is installed through GAP's PackageManager into
    the user package directory visible to libgap.  If that installation fails but GAP can run as a
    separate program, qLDPC prints instructions for installing the package for libgap before falling
    back to the separate program.  With the separate program, qLDPC installs a missing package by
    cloning its repository into the ``gap/pkg`` subdirectory of qLDPC's user cache directory (see
    :func:`qldpc.cache.get_disk_cache_path`), which qLDPC adds to the GAP root directories.

    Args:
        name: The GAP package name.
        repo: The package repository to install, if necessary.  With libgap, this is passed to GAP's
            PackageManager; with the separate program, it is cloned with Git.  Defaults to the
            package name for PackageManager or f"https://github.com/gap-packages/{name}" for Git.

    Raises:
        EOFError: If a prompt needs input, but standard input is closed.
        ModuleNotFoundError: If the package is missing and GAP cannot be called to install it.
        FileNotFoundError: If GAP cannot run and the user declines to copy GAP code and output
            manually, or if Git is needed to install the package but cannot be found.
        ValueError: If the user declines to install a missing package, or the installation fails.

    Returns:
        True if the requirement is satisfied (raises an error otherwise).
    """
    libgap = None if _subprocess_packages else _get_libgap()
    if libgap is not None:
        try:
            availability = libgap.function_factory("TestPackageAvailability")(name.lower())
        except Exception as error:
            raise ValueError(f"Could not check GAP package availability for {name}") from error
        if str(availability).lower() != "fail":
            _libgap_packages[name.lower()] = (name, repo)
            return True

        source = _get_package_manager_source(name, repo) if repo else "GAP's package distribution"
        _confirm_package_install(name, source)
        try:
            installed = _install_package_libgap(name, repo, libgap)
        except (ModuleNotFoundError, ValueError) as error:
            if not _is_gap_executable():
                raise
            print(error)
            print("Falling back to running GAP as a separate program.")
        else:
            _libgap_packages[name.lower()] = (name, repo)
            return installed

        requirements = dict(_libgap_packages)
        requirements[name.lower()] = (name, repo)
        for package, package_repo in requirements.values():
            availability = _get_output_subprocess(
                (f'Print(TestPackageAvailability("{package.lower()}"));;',)
            )
            _require_package_subprocess(
                package,
                package_repo,
                availability,
                # the user agreed to install this package from a repo, or else from GAP's package
                # distribution, so ask again before cloning a default repo instead
                confirm_install=package.lower() != name.lower() or package_repo is None,
            )
        _subprocess_packages.update(requirements)
        _libgap_packages.clear()
        require_package.cache_clear()
        return True

    availability = get_output(f'Print(TestPackageAvailability("{name.lower()}"));;')
    if availability.strip() == "fail":
        repo = repo or f"https://github.com/gap-packages/{name}"
        if not is_callable():
            raise ModuleNotFoundError(
                f"GAP package '{name}' is required but not installed.\n"
                f"You may be able to find this package at {repo}"
            )
        return _require_package_subprocess(name, repo, availability)
    return True


def clear_cache() -> None:
    """Forget which GAP backends and packages are available, so that later calls check again.

    Call this function after installing or removing GAP or a GAP package in a running Python
    session, after changing ``QLDPC_GAP_COMMAND``, or after declining a prompt that asks whether GAP
    is available.
    """
    for function in (is_callable, is_installed, _is_gap_executable, require_package):
        function.cache_clear()
    _libgap_packages.clear()
    _subprocess_packages.clear()


def _get_libgap() -> _LibGap | None:
    """Return the optional direct GAP binding, if it is importable.

    PassageMath's own library-level GAP feature uses ``sage.all__sagemath_gap`` before importing
    ``sage.libs.gap.libgap``.  Follow that supported order rather than importing the
    interactive-only ``passagemath_gap`` convenience namespace.  See the import-cycle workaround in
    PassageMath's ``sage.features.gap`` (commit
    https://github.com/passagemath/passagemath/commit/f35b8847b4226074d84c4645ea2c6eacab69e70b).
    """
    try:
        importlib.import_module("sage.all__sagemath_gap")
        module = importlib.import_module("sage.libs.gap.libgap")
    except (ImportError, OSError):
        return None
    return getattr(module, "libgap", None)


def _get_command_line() -> str:
    """Return the launch command of GAP, which the module docstring defines, as one string."""
    return os.environ.get(_COMMAND_VARIABLE, "").strip() or "gap"


def _get_command() -> list[str]:
    """Split the launch command of GAP into arguments, as the module docstring describes."""
    value = _get_command_line()
    lexer = shlex.shlex(value, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.escape = ""
    lexer.quotes = '"'
    try:
        return list(lexer)
    except ValueError as error:
        raise ValueError(f"Cannot parse {_COMMAND_VARIABLE}={value!r}: {error}") from error


@functools.cache
def _is_gap_executable() -> bool:
    """Can the GAP executable be used for package installation and evaluation?"""
    commands = [*_get_command(), "-q", "-c", r'Print(GAPInfo.Version, "\n");; QUIT;;']
    try:
        # GAP gets empty standard input, so it exits even if the program that the launch command
        # starts ignores -c and starts an interactive GAP session.
        result = subprocess.run(
            commands, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
        )
    except OSError:  # such as a missing program, or one that the system cannot run
        return False
    return bool(re.match(r"4\.\d+\.\d+", result.stdout.strip()))


def _gap_string(value: object) -> str:
    """Convert a libgap value to the corresponding Python string."""
    if isinstance(value, str):
        return value
    try:
        converted = value.sage()  # type: ignore[attr-defined]  # caught below if absent
    except (AttributeError, NotImplementedError, ValueError):
        converted = str(value)
    return converted if isinstance(converted, str) else str(converted)


def _get_output_libgap(commands: Sequence[str], libgap: _LibGap) -> str:
    """Evaluate commands through libgap while capturing GAP's printed output."""
    stream = "__qldpc_output__"
    stream_object = f"{stream}_stream"
    body = [
        f"local {stream}, {stream_object};",
        f'{stream} := "";',
        f"{stream_object} := OutputTextString({stream}, false);",
        f"SetPrintFormattingStatus({stream_object}, false);",
    ]
    for command in commands:
        command = command.rstrip()
        if not command.endswith(";") and not re.search(r"(?:do|then|else|repeat)$", command):
            command += ";"
        body.append(command.replace("Print(", f"PrintTo({stream_object}, "))
    body.extend([f"CloseStream({stream_object});", f"return {stream};"])
    direct_command = "CallFuncList(function()\n" + "\n".join(body) + "\nend, [])"

    try:
        libgap.eval(_RESET_LIBGAP_ERROR_OUTPUT)
        result = libgap.eval(direct_command)
        libgap.eval(_RESET_LIBGAP_ERROR_OUTPUT)
    except Exception as error:
        raise GAPError(
            "Error encountered when running GAP through libgap\n\n"
            f"{error}\n\nGAP command:\n{' '.join(commands)}"
        ) from error
    return _gap_string(result)


def _sanitize_commands(commands: Sequence[str]) -> tuple[str, ...]:
    """Sanitize GAP commands: don't format Print statements, and quit at the end."""
    stream = "__stream__"
    prefix = [
        f"{stream} := OutputTextUser();;",
        f"SetPrintFormattingStatus({stream},false);;",
    ]
    suffix = ["QUIT;;"]
    commands = [cmd.replace("Print(", f"PrintTo({stream}, ") for cmd in commands]
    return tuple(prefix + commands + suffix)


def _get_output_subprocess(commands: Sequence[str], use_pipe: bool = False) -> str:
    """Evaluate commands through the GAP executable."""
    commands = _sanitize_commands(commands)
    gap_root = qldpc.cache.get_disk_cache_path("gap")  # for packages that qLDPC installs
    shell_commands = [
        *_get_command(),
        "-l",
        f";{gap_root}",
        "-q",
        "--quitonbreak",
    ]
    script_input = " ".join(commands)
    if not use_pipe:
        shell_commands.extend(["-c", script_input])
        pipe_input = ""
    else:
        pipe_input = script_input
    result = subprocess.run(
        shell_commands,
        input=pipe_input,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode or result.stderr:
        parts = [f"Error encountered when running GAP (exit code {result.returncode})"]
        if result.stderr:
            parts.append(result.stderr)
        parts.append(f"GAP command:\n{' '.join(commands)}")
        raise GAPError("\n\n".join(parts))
    return result.stdout


def _confirm_package_install(name: str, source: str) -> None:
    """Ask the user for permission to install a missing GAP package from the given source."""
    response = (
        input(
            f"GAP package '{name}' is required but not installed.  Try to install it from {source}?"
            " (Y/n)"
        )
        .strip()
        .lower()
    )
    if response not in {"", "y", "yes"}:
        raise ValueError(f"Cannot proceed without the required package, {name}")


def _install_package_subprocess(name: str, repo: str) -> None:
    """Install a GAP package for the executable backend."""
    package_dir = qldpc.cache.get_disk_cache_path("gap") / "pkg" / name.lower()
    commands = ["git", "clone", repo, str(package_dir)]
    print(" ".join(commands))
    install_result = subprocess.run(commands, capture_output=True, text=True, check=False)
    if install_result.returncode:
        raise ValueError(f"Failed to install {name}\n\n{install_result.stderr}")


def _require_package_subprocess(
    name: str,
    repo: str | None,
    availability: str | None = None,
    *,
    confirm_install: bool = True,
) -> bool:
    """Ensure a GAP package is available through the executable backend."""
    if availability is None:
        availability = get_output(f'Print(TestPackageAvailability("{name.lower()}"));;')
    if availability.strip() == "fail":
        repo = repo or f"https://github.com/gap-packages/{name}"
        if confirm_install:
            _confirm_package_install(name, repo)
        _install_package_subprocess(name, repo)
    return True


def _get_package_manager_source(name: str, repo: str | None) -> str:
    """Return a source that GAP's PackageManager recognizes."""
    if repo is None:
        return name
    source = repo.rstrip("/")
    recognized_suffixes = (".git", ".hg", ".tar.gz", ".tar.bz2", "PackageInfo.g")
    return source if source.endswith(recognized_suffixes) else f"{source}.git"


def _get_libgap_install_instructions(name: str, source: str) -> str:
    """Explain how to install a package into libgap's user package directory."""
    return (
        f"To install '{name}' for libgap manually, run `sage -gap` from the Python environment "
        "where qldpc[gap] is installed, then enter:\n"
        'LoadPackage("PackageManager");\n'
        f'InstallPackage("{source}");'
    )


def _install_package_libgap(name: str, repo: str | None, libgap: _LibGap) -> bool:
    """Install a GAP package into the user package directory visible to libgap."""
    source = _get_package_manager_source(name, repo)
    instructions = _get_libgap_install_instructions(name, source)
    try:
        manager = libgap.function_factory("LoadPackage")("PackageManager")
    except Exception as error:
        raise ModuleNotFoundError(
            f"Could not load GAP's PackageManager through libgap.\n{instructions}"
        ) from error
    if _gap_string(manager).strip().lower() == "fail":
        raise ModuleNotFoundError(
            f"GAP's PackageManager is unavailable through libgap.\n{instructions}"
        )

    try:
        installed = libgap.function_factory("InstallPackage")(source, libgap.eval("false"))
    except Exception as error:
        raise ValueError(f"Failed to install {name} through libgap.\n{instructions}") from error
    if _gap_string(installed).strip().lower() in {"fail", "false"}:
        raise ValueError(f"Failed to install {name} through libgap.\n{instructions}")

    try:
        availability = libgap.function_factory("TestPackageAvailability")(name.lower())
    except Exception as error:
        raise ValueError(f"Could not verify the libgap installation of {name}") from error
    if _gap_string(availability).strip().lower() == "fail":
        raise ValueError(
            f"GAP installed {name}, but the package is still unavailable to libgap.\n{instructions}"
        )
    return True
