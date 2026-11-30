Installation
============

Start with the standard installation, then add only the optional tools that a task needs: `additional decoders <installation-decoders_>`__, `GAP <installation-gap_>`__, `matrix automorphisms <installation-bliss_>`__, or `GPU distance estimation <installation-sqetch_>`__.
The commands below assume that ``python`` selects the intended Python environment.
Optional tools can have narrower Python and platform requirements than qLDPC itself.

Standard installation
---------------------

qLDPC requires Python 3.11 or later:

.. code-block:: bash

   python -m pip install qldpc

This includes code construction and analysis tools, Stim circuit tools, and the ``ldpc`` and ``pymatching`` decoder integrations.
A small check of the installation is:

.. code-block:: bash

   python -c "from qldpc import codes; print(codes.RepetitionCode(3).get_code_params())"

The expected output is ``(3, 1, 3)``.

.. _installation-decoders:

Additional decoders
-------------------

Install the optional decoder integrations published as qLDPC extras for the platform with:

.. code-block:: bash

   python -m pip install 'qldpc[decoders]'

Alternatively, install only the extra needed for a specific decoder:

.. code-block:: bash

   python -m pip install 'qldpc[ilp]'
   python -m pip install 'qldpc[relay-bp]'
   python -m pip install 'qldpc[tesseract]'

On macOS, it may be necessary to install ``cvxpy``, which the ILP decoder requires, manually by following its `installation instructions <https://www.cvxpy.org/install>`_ before installing ``qldpc[ilp]`` or ``qldpc[decoders]``.
For a Conda-managed environment, install ``cvxpy`` with:

.. code-block:: bash

   conda install -c conda-forge cvxpy

The `Tesseract <https://github.com/quantumlib/tesseract-decoder>`_ decoder requires CPython 3.12--3.14 on macOS arm64 or Linux x86-64.
`Frontier <https://github.com/aleverrier/frontier>`_ is not published on PyPI and is not included in an extra.
Building a Frontier decoder without Frontier installed raises an error that shows how to install the version that qLDPC is tested against.
See the `decoder reference <decoders/reference.rst>`__ for backend capabilities.

.. _installation-gap:

GAP integration
---------------

Some algebra tools, code lookups, and distance estimates require `GAP <https://www.gap-system.org>`_.
For the recommended in-process integration, install qLDPC with its maintained libgap extra:

.. code-block:: bash

   python -m pip install 'qldpc[gap]'

On Python 3.13 outside Windows, this extra installs ``passagemath-gap`` for in-process GAP integration.
Elsewhere, the extra adds nothing to the standard installation.
Without ``passagemath-gap``, qLDPC runs GAP as a separate program, which it starts with the command ``gap``.
On Linux and macOS, ``conda install -c conda-forge gap`` installs a GAP program that this command starts.
To use another GAP program, such as one that is not on ``PATH``, set the environment variable ``QLDPC_GAP_COMMAND`` to a launch command that starts it, such as its full path.
The docstring of `qldpc.external.gap` explains how to write a launch command, what a GAP program started this way must do, and the manual fallback for when qLDPC cannot run GAP.

GAP on Windows
~~~~~~~~~~~~~~

Neither ``passagemath-gap`` nor conda-forge provides GAP for Windows.
GAP's own Windows installer provides no ``gap`` command either.
Instead, the GAP that it installs runs in a bundled copy of Cygwin, through the scripts ``gap.bat`` and ``gap-mintty.bat``.
The GAP developers recommend the `Windows Subsystem for Linux <https://learn.microsoft.com/en-us/windows/wsl/about>`_ (WSL) over this installer for users who are familiar with Linux.
If you install Python and qLDPC inside WSL, qLDPC runs on Linux, where ``python -m pip install 'qldpc[gap]'`` provides GAP on Python 3.13.
With Python on Windows, qLDPC can start GAP only through a ``QLDPC_GAP_COMMAND`` that meets the requirements in the docstring of `qldpc.external.gap`.
The installer's ``gap.bat`` does not meet these requirements, since it ignores its arguments.
Without such a command, use the manual fallback with the GAP console that the installer provides.
See `issue #294 <https://github.com/qLDPCOrg/qLDPC/issues/294>`_ for the status of Windows support.

.. _installation-bliss:

Matrix automorphisms
--------------------

Finding the automorphisms (symmetries) of a parity check matrix, as needed to construct some balanced product codes, requires the optional `pybliss <https://pypi.org/project/pybliss/>`_ package:

.. code-block:: bash

   python -m pip install 'qldpc[bliss]'

With ``pybliss`` installed, the `Brouwer-Zimmermann <../../src/qldpc/codes/distance/brouwer_zimmermann.md#sec-automorphism-sources>`__ and `connected-cluster <../../src/qldpc/codes/distance/connected_cluster.md#sec-symmetries>`__ exact distance searches also find and use symmetries of binary classical and quantum codes, which can make them much faster.
``pybliss`` publishes wheels for macOS arm64 and Linux x86-64; on other platforms, ``pip`` attempts to build it from source.
Unlike qLDPC, ``pybliss`` is distributed under the GPL/LGPL v3 licenses.

.. _installation-sqetch:

GPU distance estimation
-----------------------

The optional ``sqetch`` distance-estimation backend works with binary CSS codes and requires a CUDA GPU.
It is not published on PyPI and is not available as a qLDPC extra.
Install the upstream version that qLDPC is tested against, with GPU support:

.. code-block:: bash

   python -m pip install 'sqetch[gpu] @ git+https://github.com/a7b/yarn.git@e9ce9d0fcecc973988558bfee27fab6d6b8d7f97#subdirectory=sqetch'

Select it with ``code.get_distance_bound(backend="sqetch")``.
The standard installation supports CPU-based distance calculations without this backend.

Working on qLDPC
----------------

Follow the `development installation <contributing/index.rst#development-installation>`__ instructions in the contributing guide for an editable checkout and the project's validation tools.
