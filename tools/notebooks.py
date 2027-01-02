#!/usr/bin/env python3
"""Makes the notebooks in docs/colab from the tutorials, so that the two say the same: a tutorial is changed, and this is run again.

    python tools/notebooks.py           writes them
    python tools/notebooks.py --check   says which are not what the tutorials make (the tests do this)

The Python in a page becomes cells to run, and the rest text. A part of a page that is different in Colab is replaced, below."""

import json
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
SITE = "https://github.com/tenslib/tensrun-python/blob/main/docs/"

RAW = "https://raw.githubusercontent.com/tenslib/tensrun-python/main/docs/"

# What every notebook begins with, after its title.
ABOUT = f"""\
**This is a notebook: text, and code you can run.** Click on a piece of code and press Shift+Enter, from the top down. You can change any of it and run it
again.

- **Keep your own copy** with **File > Save a copy in Drive**. Without that, your changes are gone when you close it.
- **It asks for a graphics card,** which is free and makes everything much faster. If Colab has none to spare, it works without, only slower.
- **The model runs on Google's computer here,** and not on yours, so what you type goes there. On your own computer it stays with you, and the
  [tutorial]({SITE}PAGE) is the sameEND.
- **Models are downloaded for this session,** which can take a little while, and are gone when it ends.

[More about Colab]({SITE}colab.md), and how to use your own files in it."""
INSTALL = "```python\n!pip install -q tensrun\n```"

# The pages, each with what is different in Colab: what a part begins with, and what is there instead. A part is a paragraph or, for a
# heading, all that is under it. The whole programs stay out: they are for a terminal, and repeat what is above them.
WHOLE = {"## The whole program": ""}
PAGES = {
    "getting-started.md": {"**You'll need**": "", "## 1. Install it": f"## 1. Install it\n\n{INSTALL}"},
    "ask-your-documents.md": {"**You'll need**": f"{INSTALL}\n\nIt uses three models, 3.3 GB in all:", **WHOLE},
    "text-to-spreadsheet.md": {"**You'll need**": INSTALL, **WHOLE},
    "tools.md": {
        "**You'll need**": f"Not every small model is good at this. This one was trained for it.\n\n{INSTALL}",
        **WHOLE,
    },
    "pictures.md": {
        "**You'll need**": f"{INSTALL}\n\nIt takes two files, 3.1 GB in all: the model, and its projector, which is the part that turns a picture into something "
        "the model can read.",
        "`images` takes the names": "This is the picture:\n\n```python\nfrom IPython.display import Image\n\nImage(moon, width=400)\n```\n\n"
        "`images` takes the names",
        **WHOLE,
    },
    "mcp.md": {
        "**You'll need**": 'This installs what you need, and the two servers we\'ll use:\n\n```python\n!pip install -q "tensrun[mcp]" mcp-server-time mcp-server-fetch\n```',
        "```bash\npip install": "",
        "`[mcp]` adds": "",
        **WHOLE,
    },
    "how-models-work.md": {"**You'll need**": INSTALL},
    "faster.md": {"**You'll need**": INSTALL},
    "going-further.md": {"**You'll need**": INSTALL, **WHOLE},
}


def parts(page: str) -> list[tuple[str, str]]:
    """A page as texts and pieces of Python, in order: ("markdown" or "code", what it says). Other fences stay in the text."""
    found: list[tuple[str, str]] = []
    for n, piece in enumerate(re.split(r"^```python\n(.*?)^```\n?", page, flags=re.S | re.M)):
        if piece.strip():
            found.append(("code" if n % 2 else "markdown", piece.strip("\n")))
    return found


def changed(page: str, name: str) -> list[tuple[str, str]]:
    """The cells of a page, with what is different in Colab."""
    page = re.sub(r"^\[!\[Open in Colab\].*\n\n", "", page, flags=re.M)
    for start, instead in PAGES[name].items():
        # To the next heading, to the next empty line, or (to put something before it) no further than its first words.
        end = r"\n.*?(?=^## |\Z)" if start.startswith("#") else "" if instead.endswith(start) else r".*?(?=\n\n)"
        page, n = re.subn(rf"^{re.escape(start)}{end}", lambda _: instead + ("\n\n" if start.startswith("#") else ""), page, count=1, flags=re.S | re.M)
        if n != 1:
            raise SystemExit(f"{name} has no {start!r} any more: change PAGES in {__file__}")
    page = re.sub(r"([Tt]he program at the\send)( of this page)?", r"\1 of the tutorial", page)
    # A notebook has a loop of its own running, where asyncio.run refuses to start another.
    page = re.sub(r"^asyncio\.run\((.*)\)$", r"await \1", page, flags=re.M)
    title, rest = page.split("\n", 1)
    about = ABOUT.replace("PAGE", name).replace("END", ", with a whole program to copy at the end" if WHOLE.keys() <= PAGES[name].keys() else "")
    return parts(re.sub(r"\n{3,}(?=## )", "\n\n", f"{title}\n\n{about}\n\n{rest.strip()}\n"))


def notebook(name: str) -> str:
    """The notebook of a page, as the file's text."""
    page = (DOCS / name).read_text(encoding="utf-8")
    cells = []
    for n, (kind, text) in enumerate(changed(page, name)):
        if kind == "markdown":
            text = text.replace("](images/", f"]({RAW}images/")
            # Links to other pages, and within the page to a heading, lead to GitHub.
            text = re.sub(r"\]\((?!https?://)(#?)([^)]+)\)", lambda m: f"]({SITE}{name + '#' if m[1] else ''}{m[2]})", text)
        cell = {"cell_type": kind, "id": f"part-{n}", "metadata": {}, "source": text.splitlines(keepends=True)}
        cells.append({**cell, "execution_count": None, "outputs": []} if kind == "code" else cell)
    made = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(made, indent=1) + "\n"


def main() -> int:
    old = []
    for name in PAGES:
        file = DOCS / "colab" / name.replace(".md", ".ipynb")
        made = notebook(name)
        if "--check" in sys.argv:
            if not file.exists() or file.read_text(encoding="utf-8") != made:
                old.append(file.name)
        else:
            file.parent.mkdir(exist_ok=True)
            file.write_text(made, encoding="utf-8", newline="\n")
            print("Written", file)
    if old:
        print("Not what the tutorials make (run tools/notebooks.py):", *old)
    return 1 if old else 0


if __name__ == "__main__":
    sys.exit(main())
