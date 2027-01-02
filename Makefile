# Checks to run before every commit. `make check` runs them all, in the virtual environment .venv, which it makes.
#
#   ascii    the files hold ASCII characters only
#   compile  every file byte-compiles
#   types    the type hints agree with the code, and with a program that uses them (tests/typed.py)
#   test     the tests, with a tiny model they write themselves

PYTHON ?= python3
VENV = .venv

.PHONY: check ascii compile types test venv

check: ascii compile types test

ascii:
	@! git ls-files '*.py' '*.md' '*.toml' '*.yml' Makefile | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

$(VENV)/bin/pytest: pyproject.toml
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --quiet --editable '.[test]' mypy
	touch $(VENV)/bin/pytest

venv: $(VENV)/bin/pytest

compile:
	$(PYTHON) -m compileall -q src tests

types: venv
	$(VENV)/bin/mypy src
	$(VENV)/bin/mypy --strict tests/typed.py

test: venv
	$(VENV)/bin/pytest -q
