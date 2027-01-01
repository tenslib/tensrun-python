"""The tutorials' code is Python, and their links to each other lead somewhere. (That it works takes models, and is tried by hand.)"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

DOCS = Path(__file__).parent.parent / "docs"
PAGES = sorted(DOCS.glob("*.md"))


def heading(line):
    """A heading's place in a page, as GitHub names it."""
    return re.sub(r"[^\w\- ]", "", line.lstrip("#").strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_the_code_is_python(page):
    for code in re.findall(r"^```python\n(.*?)^```", page.read_text(encoding="utf-8"), re.S | re.M):
        compile(code, str(page), "exec")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_the_links_lead_somewhere(page):
    text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.S | re.M)
    for link in re.findall(r"\]\(([^)]+)\)", text):
        if link.startswith("http"):
            continue
        file, _, place = link.partition("#")
        target = page.parent / file if file else page
        assert target.exists(), link
        if place:
            assert place in {heading(line) for line in target.read_text(encoding="utf-8").splitlines() if line.startswith("#")}, link


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_nothing_is_left_to_fill_in(page):
    text = re.sub(r"^```.*?^```|`[^`]*`", "", page.read_text(encoding="utf-8"), flags=re.S | re.M)
    assert re.findall(r"\b(?:TODO|FIXME|XXX|[A-Z]+_[A-Z]+)\b", text) == []


def test_every_page_is_in_the_list():
    listed = (DOCS / "README.md").read_text(encoding="utf-8")
    assert [p.name for p in PAGES if p.name != "README.md" and f"({p.name})" not in listed] == []


def test_the_notebooks_are_what_the_tutorials_make():
    made = subprocess.run([sys.executable, DOCS.parent / "tools" / "notebooks.py", "--check"], capture_output=True, text=True)
    assert made.returncode == 0, made.stdout + made.stderr
