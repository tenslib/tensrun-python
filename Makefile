# Checks to run before every commit. `make check` runs them all, in the virtual environment .venv, which it makes.
#
#   ascii    the files hold ASCII characters only
#   compile  every file byte-compiles
#   test     the tests, with a tiny model they write themselves

PYTHON ?= python3
VENV = .venv

.PHONY: check ascii compile test venv

check: ascii compile test

ascii:
	@! git ls-files '*.py' '*.md' '*.toml' '*.yml' Makefile | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

$(VENV)/bin/pytest: pyproject.toml
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --quiet --editable '.[test]'
	touch $(VENV)/bin/pytest

venv: $(VENV)/bin/pytest

compile:
	$(PYTHON) -m compileall -q src tests

test: venv
	$(VENV)/bin/pytest -q
