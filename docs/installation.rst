Installation
============
*NiTransforms* is distributed via *Pypi* and can easily be installed
within your Python distribution with::

  python -m pip install nitransforms

Alternatively, you can install the bleeding-edge version of the software
directly from the GitHub repo with::

  python -m pip install git+https://github.com/nipy/nitransforms.git@master

To verify the installation, you can run the following command::

  python -c "import nitransforms as nt; print(nt.__version__)"

You should see the version number.

Developers
----------
Advanced users and developers who plan to contribute with bugfixes, documentation,
etc. can first clone our Git repository::

  git clone https://github.com/nipy/nitransforms.git


and use `pixi <https://pixi.sh>`__ to manage the development environments::

  cd nitransforms
  pixi run -e dev test
  pixi run -e docs docs

* ``pixi run -e dev test`` runs the tests on the newest supported Python.
  Use ``-e min`` for the oldest supported Python with the lowest supported dependencies,
  or ``-e py312`` to ``-e py314`` for a specific Python version.
* ``pixi run -e docs docs`` builds the HTML documentation into ``docs/_build/html``.
* Tests that need the optional test data look for it in ``TEST_DATA_HOME``
  (default: ``~/.nitransforms/testdata``).
* Tests that need ANTs or FSL run only in the ``dev`` environment.

Without pixi, install the tool in *editable* mode instead::

  python -m pip install -e .

With or without pixi, install the `pre-commit <https://pre-commit.com/>`__ hooks
that check style and spelling (for example, with `uv <https://docs.astral.sh/uv/>`__)::

  uvx pre-commit install
