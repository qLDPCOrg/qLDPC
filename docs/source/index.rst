qLDPC documentation
===================

``qLDPC`` is a Python toolkit for constructing and analyzing finite-size `quantum low-density parity-check codes <https://errorcorrectionzoo.org/c/qldpc>`_, as well as `stabilizer <https://errorcorrectionzoo.org/c/stabilizer>`_ and `subsystem <https://errorcorrectionzoo.org/c/oecc>`_ codes more broadly.
It provides shared implementations and scientific conventions that researchers and their AI assistants can inspect, combine, and extend.
The `project goals <../../README.md#sec-goals>`__ guide its support for exploration, scientific clarity, checking and reproduction, and learning.

Use the `library map <library_map.rst>`__ to understand qLDPC's data model and package structure, the `examples <examples/index.rst>`__ to learn concepts and adapt complete workflows, and the `qldpc` API reference for exact signatures and construction-specific literature.

Installation
------------

``qLDPC`` requires Python 3.11 or later and can be installed from the Python Package Index (PyPI):

.. code-block:: bash

   python -m pip install qldpc

See the `installation guide <installation.rst>`__ for optional decoders, GAP integration, GPU distance estimation, and troubleshooting.

Quickstart
----------

.. code-block:: python

   from sympy.abc import x, y

   from qldpc import codes

   # build the bivariate bicycle "gross code" with parameters [[144, 12, 12]]
   code = codes.BBCode({x: 12, y: 6}, x**3 + y + y**2, y**3 + x + x**2)

   print(code)                              # a human-readable summary of the code
   print("physical qubits:", len(code))     # number of physical qubits, n
   print("logical qubits:", code.dimension) # number of logical qubits, k

The gross code is also available as the named construction, ``codes.GrossCode()``.

Where to go next
----------------

* `Installation <installation.rst>`__ explains the standard setup and optional tools for specific tasks.
* `Library map <library_map.rst>`__ explains how qLDPC represents codes, what each package does, common tasks, and current limitations.
* `Exact-search performance and tuning <exact_search_tuning.rst>`__ suggests what to try when exact distance searches or logical-operator counts are slow or memory-hungry.
* `Decoders <decoders/index.rst>`__ explains how to choose a decoder, use it in decoding workflows, or use a decoder of your own.
* `Examples <examples/index.rst>`__ walk from code construction through code-capacity and circuit-level simulations to exact fault-tolerance certificates.
* The `qldpc` API reference documents every public class and function.
* `Contributing <contributing/index.rst>`__ explains how to make a change and the standards that a change must satisfy.
* `Reviewing changes <contributing/reviewing.rst>`__ describes the maintainer workflow for reviewing changes.
* `Decisions and recommendations <contributing/decisions.rst>`__ describes the maintainer workflow for recommending and making decisions.

.. github display off

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: User guide

   installation
   library_map
   exact_search_tuning
   decoders/index

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Contributing

   contributing/index

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Maintainer workflow

   contributing/reviewing
   contributing/decisions

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Examples

   examples/index

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: API Reference

   autoapi/index

.. github display on
