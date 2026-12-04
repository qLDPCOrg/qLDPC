Writing standard
================

This standard covers prose in comments, docstrings, documentation, and example notebooks, and where each kind of documentation belongs.
The `code standard <code.rst#simplicity-and-clarity>`__ covers names and the comments that outline long blocks of code.

Prose style
-----------

* Write and review prose by purpose: it says what its reader needs, not everything that is true.
  For each paragraph, docstring section, or comment, ask what its reader needs from it, and whether that reader would miss it if it were gone.
  If not, delete it, or point to where the information lives.
  If so, state its message in one line, then write the simplest text that gets that message across, without tangents or restated implementation details.
  If unsure, keep it only if a standard may call for it, such as a contract, a limitation, or a correctness argument, or if it saves its reader effort.
  Judge text by its reader's effort, not its length.
* Fix unclear text by cutting or restructuring it before adding words.
* Fix a false or overstated claim by cutting it if readers do not need it.
  Otherwise, narrow it to what is known, as from ``for all codes`` to ``for CSS codes``, rather than first stating it more exactly.
  Where the code gives a wrong result outside the narrowed claim, also state that limitation, or make the code fail explicitly.
* A docstring says what its object does, and what its arguments and results mean where the signature and summary line leave that unclear.
  Beyond that, state a detail of its contract only when a reader who knows the subject's standard terms could reasonably expect something else, and so get a wrong or materially misleading result without an error.
  An expectation is reasonable if it has a source, such as the literature, a similar function, or a name.
  Also state limitations and security risks, and what other standards call for, such as assumptions and side effects.
  For example, say that the distance of a subsystem code is dressed, since the literature also defines a bare distance, but not that an empty batch of syndromes decodes to an empty batch of errors.
  Include examples, conventions, notes, or steps where they materially reduce the effort to understand or use the object.
* Prefer short sentences with one idea each.
  Split a sentence with stacked clauses, parenthetical asides, or chains of semicolons rather than compressing it.
  Lay out structure, cases, conventions, and steps point by point, as in a list, rather than in a dense paragraph.
* Phrase each sentence as a fluent technical writer would, in common words and idioms, keeping the standard terms of the subject.
  Rewrite a phrase that is exact but unusual: write ``terms with specific meanings``, not ``terms used in senses of their own``.
* Describe what code does, not how it used to work.
  Mention a rejected approach only where a reader needs it to make a choice or interpret a result.
  Give readers a sense of what happens, and point to where details live rather than repeating or counting them.
  For example, the docstrings of ``qldpc.circuits`` and ``qldpc.decoders`` point to the package's ``_layering_test.py`` for its import layers instead of listing them.
  Enumerate cases, options, or modules only when readers can use the enumeration, whether it is a list or prose.
  Check that what prose states or implies matches what the code does, and update the prose when the code changes.
* In substantial scientific exposition, introduce a problem and explain why it matters before describing implementation details, and include background only where it helps intended readers.
* Introduce or explicitly identify an object, quantity, or concept before using a definite reference or pronoun, and check that each such reference can mean only the one intended.
  A clear name or defining description is sufficient; identical wording need not appear earlier.

  * **Unclear without prior context:** ``Run a simulation and check the estimate.``
  * **Clear:** ``Run a simulation to estimate a failure rate, then check that estimate.``

* When a text mentions an object, quantity, or concept more than once by a long description, give it a short name or a symbol, such as one that the code or the literature uses.
  Then use that name, rather than repeating a long description or chaining noun phrases.

  * **Repeated noun phrases:** ``If the rank of the checks equals the rank of their X parts plus the rank of their Z parts, ...``
  * **Named once:** ``Let H_X and H_Z be the X and Z parts of the checks H.  If rank(H) = rank(H_X) + rank(H_Z), ...``

* Use the serial (Oxford) comma before the conjunction in a list of three or more items, as in ``X, Y, and Z``.
* Docstrings use the section format of the Google convention, such as ``Args:`` and ``Returns:``.
* Python comments and docstrings use ordinary paragraphs: separate sentences with two spaces and fill lines to the 100-column limit.
* Write the docstring of a package's ``__init__.py`` in plain text.
  Readers often first meet a package through ``help()``, which shows that docstring unrendered.
  Mark lists with hyphens, put names and paths in double backticks, write URLs in full, and use no roles, directives, tables, or link markup.
* Keep one prose sentence per physical source line in repository ``.rst`` and ``.md`` files and notebook Markdown cells.
  Put ``First sentence.`` and ``Second sentence.`` on separate source lines; leave code blocks, equations, and table syntax intact.
  For a pull request description, use the paragraph formatting in the `pull request standard <pull_requests.rst>`__ instead.
* Open each document by saying plainly what it is for: what it holds or what it helps a reader do.
  Where a section opens by saying what it holds, do so just as plainly.
  Do not frame a document or section as the answer to a question that the reader may not have asked, or as a defense against an objection that they may not have raised.
  For example, write ``proves that the search finds exact minimum weights``, not ``explains why each answer stays exact``.
  An example notebook still opens with the question that it answers, as `Example notebooks <writing-notebooks_>`__ describes.
* Give each section a short heading that says what the section holds.
  A heading makes sense to a reader who knows only the document's title and the headings of the sections that contain it, as in a table of contents.

.. _writing-documentation:

Where documentation belongs
---------------------------

* Put each rule that a change must satisfy in exactly one `standard <index.rst>`__; each standard covers one topic.
  In guides, which explain how qLDPC works and how to make a change, link to the relevant standard rather than restating its rules.
* ``AGENTS.md`` holds how agents behave, such as when they act on their own and which changes need approval, and may remind agents of a rule elsewhere in one sentence that links to it.
  Put anything that people need in a guide or a standard, never only in ``AGENTS.md``.
* Keep each page focused on one topic or task, and small enough to read whole.
  Split a page that grows too long or covers more than one topic.
* Put explanations that span packages in the `library map <../../library_map.rst>`__, exact API behavior in docstrings, and executable workflows in ``examples/``.
  A package's README helps a reader find their way in the package, without repeating its guides.
  An experiment's README says what the experiment does, what it outputs, and how to run it, including a cheap trial run that works.
  It warns only of pitfalls that would make its results wrong, misleading, or irreproducible.
* Write each statement next to what it describes, and point references from the specific to the general, so that a change stays local.
  A docstring, comment, or guide explains its object without relying on the code or documents that extend or use that object.
  It may name one of them as an example, but only the library map and the guides to workarounds may list them.
  A hand-written map of code, such as the library map or a README's map of modules, is selective, and no check requires it to be complete.
  A list that must be complete, such as a reference of public items or settings, is generated where a standard tool can generate it, as AutoAPI lists the public symbols; otherwise a check requires it to cover each item.
  Apart from such checks, a rule or check that ties code to a document requires the code to point to the document, not the reverse.
* Refer to qLDPC's code and documents by name or label, never by line or section number.
  Pages written under ``docs/source/`` are reStructuredText, which Sphinx renders; documents elsewhere, such as package guides and READMEs, are Markdown.
  Code and documents cite a section of a Markdown document by its label, as in ``brouwer_zimmermann.md#sec-completion-tables``.
  The label is an anchor ``<a name="sec-…"></a>`` alone on the line above the section's heading, and a change that cites an unlabeled section adds one.
  A page under ``docs/source/`` links to the label by a relative link.
  A public docstring other than a package's links to it through the ``:guide:`` role with the path of a document under ``src/qldpc/``.
  For a document elsewhere, it uses the ``:repo:`` role with the document's path from the repository root.
  A Markdown document links to it by a relative link or a GitHub URL.
  A package's docstring gives the section's GitHub URL, and comments and other docstrings cite it as in the example above.
  A section of an ``.rst`` document keeps its Sphinx label.
  A docstring cites it with ``:ref:``, but a package's docstring gives the section's URL on Read the Docs.
  A page under ``docs/source/`` or a Markdown document links to it by a relative link with the label as the fragment, as in ``reviewing.rst#review-rounds``.
  A page under ``docs/source/`` may also link to a label within itself, as in ```rounds <review-rounds_>`__``.
* Pages under ``docs/source/`` use no roles or directives that only Sphinx knows, apart from ``toctree``, ``currentmodule``, and directives that document code, such as ``autofunction``, so that GitHub renders them too.
  They link to the site's pages and to the repository's files and directories by anonymous relative links, as in ```library map <library_map.rst>`__``.
  They name a Python object by its shortest public path in single backticks, as in ```qldpc.codes.CSSCode```, or after ``.. currentmodule::`` by its path in that module.
  A page may instead link a package or module to its source by a relative link, as in ```qldpc.codes <../../src/qldpc/codes>`__``, so that GitHub readers can open it.
  An index page links each of its subpages in its prose, and hides a ``toctree`` that repeats those links.
  Each ``toctree`` stays at the end of the section whose navigation it defines.
  Wrap every directive that only Sphinx knows between ``.. github display off`` and ``.. github display on`` to hide it on GitHub.
* Some guides explain how a package's code works, as those of ``codes/distance/`` and ``circuits/certification/`` do; the guides to workarounds do not.
  Such a guide, not the code, gives the correctness arguments for the package's code, such as why a bound holds.
  A function, class, or module of the package cites each section of such a guide that explains it, and any code cites each section that it relies on.
  Each citation sits once in the docstring, or in a comment at each step that relies on the section, and may state in a clause what the section proves.
  Of qLDPC's code, such a guide names only modules, public API as the `code standard <code.rst>`__ defines it, and settings, such as environment variables and the fields of ``SearchTuning`` in ``codes/distance/``.
  To find the code that such a guide explains, search for its labels.
* Mention a measurement that bears on a choice in the code only when it is the reason for the choice: when the code would do otherwise without it, as when one way of building stim circuits is much faster than another.
  Then give a rounded factor or figure, such as "about 10 times faster", without machines or pull requests.
  Measurements that only check a choice made on other grounds, such as a heuristic, go in the pull request description when review needs them; a heuristic may still state the rough costs that it assumes.
* Where text states the time that code takes or the memory that it uses, state how that grows, as far as it is known, as in ``memory at most proportional to the number of faults times the number of checks``.
  Give a figure only where readers need it, and only if a limit or formula in the code, or a measurement, backs it.
  Name the inputs and the work that a figure covers, such as one step or each thread, and count all the memory of that work, as in ``for codes of at most 1000 qubits, building the table takes up to about 700 MiB``.
  This bullet does not apply to a factor or figure that is the reason for a choice, or to the costs that a heuristic assumes, which the bullet on measurements covers.
  Text may also give the cost of a particular run that it describes, such as an example or an experiment's trial run.
* The notebooks under ``docs/source/examples/`` are links to the canonical files under ``examples/``.
  Edit the canonical notebook, not the documentation-tree link.
* After changing a notebook example, refresh its saved outputs by executing the entire canonical notebook in an offline, editable installation.
* When a public limitation changes, update the relevant function or class docstring and every README or guide that repeats it in the same pull request.

.. _writing-notebooks:

Example notebooks
~~~~~~~~~~~~~~~~~

Example notebooks should help readers understand and adapt a scientific workflow, not merely show that API calls run.
Use the smallest meaningful example, make it easy to adapt to a new question, and point to the relevant literature and implementation.

* **Purpose:** before implementation details, introduce the question that the example answers, and why it is useful, to readers still exploring what is possible.
* **Framing:** say what the example enables, and describe its choices as choices for that example.
  Avoid straw-man contrasts and assumptions that the reader needs correcting, but keep contrasts that clarify assumptions, genuine alternatives, or limitations.
* **Background and assumptions:** introduce the concepts, quantities, notation, and scientific assumptions that the example needs, without turning it into a textbook chapter.
* **Terminology:** define metrics and any conditioning, such as on accepted shots, where they first appear, then use short names consistently.
* **Interpretation:** explain how outputs, assertions, and figures answer the question.
  Distinguish demonstrations of an interface from scientific checks, and exact results from estimates or bounds.
  Say what a result does not establish when that affects its meaning.
* **Figures:** explain shared plot conventions, such as reference lines and uncertainty bands, before the first figure that uses them.

Review the prose, code, and saved outputs together as the intended reader would; running without errors does not make an example clear or meaningful.
Explain ideas and decisions rather than narrating each API call; related cells may share a few focused sentences.
