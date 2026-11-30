Standards
=========

Standards state the rules that a change to qLDPC must satisfy, one topic per standard.
They take precedence over existing code: code that breaks a rule is debt to fix, not a precedent to copy.
The `kinds-of-change table <../index.rst#kinds-of-change>`__ lists which standards apply to each kind of change, and a `review <../reviewing.rst>`__ checks a change against them.

* The `code standard <code.rst>`__ covers public names, the organization of source files, and simple, clear code.
* The `writing standard <writing.rst>`__ covers prose and where each kind of documentation belongs.
* The `testing standard <testing.rst>`__ covers what tests guard and the conditions under which they run.
* The `implementation standard <implementation.rst>`__ covers code constructions, algebra, circuits, and external integrations.
* The `decoder standard <decoders.rst>`__ covers the decoders that ship with qLDPC and the plumbing that builds them.
* The `deprecation standard <deprecations.rst>`__ covers deprecations and future changes to released public APIs.
* The `pull request standard <pull_requests.rst>`__ covers pull request descriptions.

.. github display off

.. toctree::
   :maxdepth: 1
   :hidden:

   code
   writing
   testing
   implementation
   decoders
   deprecations
   pull_requests

.. github display on
