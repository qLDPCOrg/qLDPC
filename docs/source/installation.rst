Installation
============

Standard installation
---------------------

qLDPC requires Python 3.11 or later:

.. code-block:: bash

   python -m pip install qldpc

.. _installation-decoders:

Additional decoders
-------------------

Install the decoder extras available on your platform with:

.. code-block:: bash

   python -m pip install 'qldpc[decoders]'

Alternatively, install only the extra needed for a specific decoder:

.. code-block:: bash

   python -m pip install 'qldpc[ilp]'
   python -m pip install 'qldpc[relay-bp]'
   python -m pip install 'qldpc[tesseract]'

On macOS, if ``cvxpy``, which the ILP decoder requires, fails to install, install it first by its `instructions <https://www.cvxpy.org/install>`_ or with ``conda install -c conda-forge cvxpy``.
The `Tesseract <https://github.com/quantumlib/tesseract-decoder>`_ decoder requires CPython 3.12--3.14 on macOS arm64 or Linux x86-64.
`Frontier <https://github.com/aleverrier/frontier>`_ is not published on PyPI and is not included in an extra.
See the `decoder reference <decoders/reference.rst>`__ for backend capabilities.

.. _installation-gap:

GAP integration
---------------

Some algebra tools, code lookups, and distance estimates require `GAP <https://www.gap-system.org>`_.
Install the ``gap`` extra:

.. code-block:: bash

   python -m pip install 'qldpc[gap]'

The extra installs ``passagemath-gap`` only on Python 3.13 outside Windows.
Otherwise, on Linux and macOS, install GAP with ``conda install -c conda-forge gap``.
On Windows, the GAP developers recommend the `Windows Subsystem for Linux <https://learn.microsoft.com/en-us/windows/wsl/about>`_, where the Linux commands work.
See `issue #294 <https://github.com/qLDPCOrg/qLDPC/issues/294>`_ for the status of Windows support.
See `qldpc.external.gap` for how qLDPC launches GAP, and for its fallbacks.

.. _installation-bliss:

Matrix automorphisms
--------------------

Finding the automorphisms of a parity check matrix, as for some balanced product codes and for faster `Brouwer-Zimmermann <../../src/qldpc/codes/distance/brouwer_zimmermann.md#sec-automorphism-sources>`__ and `connected-cluster <../../src/qldpc/codes/distance/connected_cluster.md#sec-symmetries>`__ distance searches, requires the optional `pybliss <https://pypi.org/project/pybliss/>`_ package:

.. code-block:: bash

   python -m pip install 'qldpc[bliss]'

``pybliss`` has wheels only for macOS arm64 and Linux x86-64; elsewhere, ``pip`` builds it from source.
Unlike qLDPC, ``pybliss`` is distributed under the GPL/LGPL v3 licenses.

.. _installation-sqetch:

GPU distance estimation
-----------------------

The optional ``sqetch`` distance-estimation backend works with binary CSS codes and requires a CUDA GPU.
Install it with:

.. code-block:: bash

   python -m pip install 'sqetch[gpu] @ git+https://github.com/a7b/yarn.git@e9ce9d0fcecc973988558bfee27fab6d6b8d7f97#subdirectory=sqetch'

Select it with ``code.get_distance_bound(backend="sqetch")``.

Working on qLDPC
----------------

For an editable checkout, see the `development installation <contributing/index.rst#development-installation>`__.
