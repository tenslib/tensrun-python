# Ask questions about your own documents

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/ask-your-documents.ipynb)

A language model only knows what it was trained on, and that doesn't include your files. But if you find the right few paragraphs and put them in front of it,
it can answer from those. This page builds that: a program that reads a whole book, finds the parts that matter to your question, and answers from them, showing
you where it looked.

The book is *The Wind in the Willows*, because it's free, it's fun, and you can tell when an answer is wrong. At the end you swap it for your own files.

**You'll need** `pip install tensrun` and about 3.3 GB of space for three models, which download the first time they're used:

| Model | Size | Its job |
|---|---|---|
| `BAAI/bge-small-en-v1.5` | 0.13 GB | turns text into numbers, for searching by meaning |
| `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` | 0.64 GB | puts what was found in a better order |
| `goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S` | 2.5 GB | writes the answer |

## 1. Get the text

```python
import urllib.request
from pathlib import Path

book = Path("willows.txt")
if not book.exists():
    urllib.request.urlretrieve("https://www.gutenberg.org/cache/epub/289/pg289.txt", book)

text = book.read_text(encoding="utf-8-sig")
text = text.split("***")[2]      # the book itself, without Project Gutenberg's notes before and after
print(len(text.split()), "words")
```

If the download fails, open [that address](https://www.gutenberg.org/cache/epub/289/pg289.txt) in a browser and save it as `willows.txt`.

## 2. Cut it into passages

A whole book is too much to read for every question, so cut it into pieces of a few paragraphs each. Cut between paragraphs where you can, so that each piece
makes sense by itself. A very long paragraph has to be cut too, because a search model can only read so much at once (this one about 350 words), and `textwrap`
does that:

```python
import re
import textwrap

def passages(text, size=800):
    """The text in pieces of a few paragraphs, of at most about `size` characters."""
    pieces, piece = [], ""
    for paragraph in re.split(r"\n\s*\n", text):
        for part in textwrap.wrap(paragraph, size):      # one part, unless it's a very long paragraph
            if piece and len(piece) + len(part) > size:
                pieces.append(piece)
                piece = ""
            piece = f"{piece}\n{part}".strip()
    return [*pieces, piece] if piece else pieces

pieces = passages(text)
print(len(pieces), "passages")
```

The size is a balance. Large pieces hold several subjects at once, which makes them harder to find. Small ones lose what they're about.

## 3. Search by meaning

An embedding model turns a text into a list of numbers, and texts that mean similar things get similar numbers. So do it to every passage once, and keep the
result:

```python
import json
import tensrun

SEARCH = "BAAI/bge-small-en-v1.5"

index = Path("willows.json")
if not index.exists():
    index.write_text(json.dumps(tensrun.embed(SEARCH, pieces)))      # about 40 seconds on a processor
vectors = json.loads(index.read_text())
```

To search, do the same to the question and see which passages are nearest. Multiplying the numbers in pairs and adding them up gives a score, and higher is
nearer:

```python
def search(question, count=5):
    """The places in `pieces` of the passages nearest to the question."""
    asked = tensrun.embed(SEARCH, "Represent this sentence for searching relevant passages: " + question)
    scores = [sum(a * b for a, b in zip(asked, vector)) for vector in vectors]
    return sorted(range(len(pieces)), key=lambda i: -scores[i])[:count]

for i in search("How did Toad get out of his bedroom?"):
    print(i, pieces[i][:90].replace("\n", " "))
```

The words in front of the question are this model's own. Embedding models are often trained with a phrase like that, and their page on Hugging Face says which.

## 4. Put the best first

That search is quick but rough, because it never sees the question and the passage together. A reranker does: it reads both and scores how well one answers the
other. It's much slower, so give it the 20 best from the first search and not the whole book:

```python
RERANK = "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF"

def find(question, count=5):
    near = search(question, 20)
    best = tensrun.rerank(RERANK, question, [pieces[i] for i in near], top_n=count)
    return [near[found["index"]] for found in best]

for i in find("How did Toad get out of his bedroom?"):
    print(i, pieces[i][:90].replace("\n", " "))
```

Now the passage that says it, where Toad knots his sheets together and climbs out of the window, is at the top. Before, it wasn't among the first five.

Is that worth another model? I tried 15 questions about the book. The passage with the answer was among the first five for 8 of them by searching alone, and for
10 with the reranker. It took about a second a question on a Mac, and 20 seconds on a computer with no graphics card. There you may prefer to leave this step
out, and use `search` where the rest of this page says `find`.

Neither finds everything. Ask what's in the picnic basket, and you won't get the page where the Rat says it all in one breath:
"coldtonguecoldhamcoldbeefpickledgherkins", and on from there.

## 5. Answer

Number the passages, put them before the question, and tell the model to use nothing else:

```python
MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"

RULES = """Answer the question from the numbered passages alone, in a sentence or two, with the number of the passage after it, like [2].
If they don't say, answer: The passages don't say."""

def ask(question):
    found = [pieces[i] for i in find(question)]
    numbered = "\n\n".join(f"[{n}] {piece}" for n, piece in enumerate(found, 1))
    answer = tensrun.run(MODEL, f"{numbered}\n\nQuestion: {question}", system=RULES, temperature=0, thinking=False)
    return answer, found

for question in ["Who came to sing carols at the Mole's house?", "How did Toad get out of his bedroom?", "What colour is the Badger's bicycle?"]:
    answer, found = ask(question)
    print(question, "\n  ", answer)
```

```text
Who came to sing carols at the Mole's house?
   The field-mice came to sing old-time carols at the Mole's house [3].
How did Toad get out of his bedroom?
   He knotted the sheets from his bed together and tied one end of the improvised rope round the central mullion of the handsome Tudor window and then scrambled out [1].
What colour is the Badger's bicycle?
   The passages do not say.
```

Yours may be worded a little differently. `temperature=0` makes the model choose its likeliest words, which is what you want for facts.

The second rule matters most. Without a way to say "I don't know", a model will usually find something to say.

## 6. Check it

The number after the answer tells you where to look. You can go further, and have the model copy out the words that support its answer. Then your program can
check that they're really there:

```python
from dataclasses import dataclass
from typing import Annotated

@dataclass
class Evidence:
    answer: Annotated[str | None, "the answer to the question in a sentence, or null if the passages don't say"]
    quote: Annotated[str | None, "the words of a passage that say so, copied exactly"]

def plain(text):
    return re.sub(r"\W+", " ", text).lower()

def evidence(question):
    found = "\n\n".join(pieces[i] for i in find(question))
    got = tensrun.extract(MODEL, f"{found}\n\nQuestion: {question}", Evidence)
    there = bool(got.quote) and plain(got.quote) in plain(found)
    return got, there

for question in ["What did the young hedgehogs have for breakfast?", "How did Toad get out of his bedroom?"]:
    got, there = evidence(question)
    print(question, "\n  ", got.answer, "\n  ", got.quote, "\n  ", "in the book" if there else "NOT in the book")
```

The porridge is right, and the oatmeal and the wooden bowls are in the quote. But look at Toad. The step before got him right, and this time I was told that he
locked the door and drew the curtains. The quote really is in the book, but it's from another day, when he sets out a row of chairs and sings to them. So a
check like this catches words that were made up, and not words that were misunderstood. For anything that matters, show the person the quote and let them judge.

## Your own files

Everything above works on any text. For a folder of notes, keep the name of the file with each passage, so that an answer can say where it came from:

```python
def read_folder(folder):
    """The passages of every .txt and .md file in a folder, each with its file's name at the top."""
    return [
        f"{path.name}: {piece}"
        for path in sorted(Path(folder).rglob("*")) if path.suffix in (".txt", ".md")
        for piece in passages(path.read_text(encoding="utf-8", errors="replace"))
    ]

print(len(read_folder(".")), "passages in this folder")
```

- **PDF and Word files** need turning into text first, for example with `pypdf` or `python-docx`.
- **When the files change,** make the index again. This page remakes it if you delete `willows.json`.
- **With thousands of passages,** use NumPy, as below.
- **Other languages** need an embedding model made for them. `BAAI/bge-small-en-v1.5` is for English.

## Large collections

One book is quick to search. With thousands of passages, all that multiplying adds up, and the JSON file gets big. NumPy does the sums all at once. Install it with
`pip install numpy`, and ask for an array with `numpy=True`:

```python
import numpy as np

saved = Path("willows.npy")
if not saved.exists():
    np.save(saved, tensrun.embed(SEARCH, pieces, numpy=True))
table = np.load(saved)
print(table.shape, "passages and numbers,", saved.stat().st_size // 1000, "KB where the JSON has", index.stat().st_size // 1000)

def search(question, count=5):
    """The places in `pieces` of the passages nearest to the question, as before but all at once."""
    asked = tensrun.embed(SEARCH, "Represent this sentence for searching relevant passages: " + question, numpy=True)
    return np.argsort(-(table @ asked))[:count].tolist()

print(search("How did Toad get out of his bedroom?"))
```

Everything above works with this `search` in place of the first one. For 2,000 passages and a model that makes 1,024 numbers for each, comparing them all took me
half a millisecond in place of 94. Making the numbers in the first place takes as long as ever, because that's the model's work. Beyond a few hundred thousand
passages, look at a vector database.

## When an answer is wrong

Print what `find` returned, and look there before you blame the model. If the right passage isn't among them, the model never saw it. Try more passages
(`count=8`), a different size, or the words the text itself uses: a book from 1908 says "motor-car", not "car". If the right passage is there and the answer is
still wrong, try a larger model, or `thinking=True`.

Searching finds the passages that are about something, so it's no good for questions about the whole text, such as "How many people are in this book?". For
those, see [longer texts](text-to-spreadsheet.md#longer-texts).

## The whole program

```python
import json
import re
import sys
import textwrap
import urllib.request
from pathlib import Path

import tensrun

SEARCH = "BAAI/bge-small-en-v1.5"
RERANK = "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF"
MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"
RULES = """Answer the question from the numbered passages alone, in a sentence or two, with the number of the passage after it, like [2].
If they don't say, answer: The passages don't say."""


def passages(text, size=800):
    """The text in pieces of a few paragraphs, of at most about `size` characters."""
    pieces, piece = [], ""
    for paragraph in re.split(r"\n\s*\n", text):
        for part in textwrap.wrap(paragraph, size):      # one part, unless it's a very long paragraph
            if piece and len(piece) + len(part) > size:
                pieces.append(piece)
                piece = ""
            piece = f"{piece}\n{part}".strip()
    return [*pieces, piece] if piece else pieces


def read_book():
    book = Path("willows.txt")
    if not book.exists():
        urllib.request.urlretrieve("https://www.gutenberg.org/cache/epub/289/pg289.txt", book)
    return passages(book.read_text(encoding="utf-8-sig").split("***")[2])


def read_index(pieces):
    index = Path("willows.json")
    if not index.exists():
        print("Reading the book, which takes a moment the first time...")
        index.write_text(json.dumps(tensrun.embed(SEARCH, pieces)))
    return json.loads(index.read_text())


def find(question, pieces, vectors, count=5):
    asked = tensrun.embed(SEARCH, "Represent this sentence for searching relevant passages: " + question)
    scores = [sum(a * b for a, b in zip(asked, vector)) for vector in vectors]
    near = sorted(range(len(pieces)), key=lambda i: -scores[i])[:20]
    best = tensrun.rerank(RERANK, question, [pieces[i] for i in near], top_n=count)
    return [pieces[near[found["index"]]] for found in best]


def ask(question, pieces, vectors):
    found = find(question, pieces, vectors)
    numbered = "\n\n".join(f"[{n}] {piece}" for n, piece in enumerate(found, 1))
    for text in tensrun.run(MODEL, f"{numbered}\n\nQuestion: {question}", system=RULES, temperature=0, thinking=False, stream=True):
        print(text, end="", flush=True)
    print("\n")
    for n, piece in enumerate(found, 1):
        print(f"  [{n}] {' '.join(piece.split())[:100]}...")


if __name__ == "__main__":
    pieces = read_book()
    vectors = read_index(pieces)
    ask(" ".join(sys.argv[1:]) or "What did the young hedgehogs have for breakfast?", pieces, vectors)
```

Save it as `ask.py` and run `python ask.py "What did Toad dress up as?"`.
