# Work with pictures

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/pictures.ipynb)

Some models can see. You can ask them what's in a photo, have them describe a whole folder, or get them to read a pile of receipts into a spreadsheet. This page
does all three.

**You'll need** `pip install tensrun`, and about 3.1 GB of space. It takes two files: the model, and its projector, which is the part that turns a picture into
something the model can read.

## 1. Ask about a picture

```python
import urllib.request
from pathlib import Path
import tensrun

MODEL = "goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S"
EYES = "ggml-org/gemma-4-E2B-it-GGUF:mmproj-gemma-4-E2B-it-Q8_0.gguf"

def fetch(url, name):
    """Downloads a file, unless it's here already."""
    if not Path(name).exists():
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        Path(name).write_bytes(urllib.request.urlopen(request).read())
    return name

moon = fetch("https://images-assets.nasa.gov/image/as11-40-5875/as11-40-5875~medium.jpg", "moon.jpg")
print(tensrun.run(MODEL, "What's happening in this picture? Two sentences.", images=[moon], projector=EYES, thinking=False))
```

`images` takes the names of PNG or JPEG files, or their bytes. Other kinds, such as HEIC from an iPhone or WebP, need converting first. Pillow does that in a
line: `Image.open("photo.webp").convert("RGB").save("photo.jpg")`.

## 2. Keep asking

In a chat you show a picture once, and then talk about it:

```python
chat = tensrun.chat(MODEL, projector=EYES, thinking=False, system="Answer in a sentence or two.")
print(chat.say("What can you see on the ground?", images=[moon]))
print(chat.say("What is next to the astronaut?"))
print(chat.say("Write a cheerful caption for it."))
```

You can show several at once, and refer to them in order:

```python
party = fetch("https://www.gutenberg.org/cache/epub/28885/images/p0084-insert2.jpg", "party.jpg")
print(tensrun.run(MODEL, "Which of these is a photograph, the first or the second? Answer in one sentence.", images=[moon, party], projector=EYES, thinking=False))
```

The second one is Arthur Rackham's drawing of the Mad Hatter's tea party. This model is much worse at that: when I asked, it couldn't say who was at the table,
and took the Hatter's top hat for a fedora. Small models are best at photos of ordinary things and at printed words.

## 3. Describe a whole folder

Descriptions for a website, or so that you can search your photos by what's in them:

```python
import json

descriptions = {}
for picture in sorted(Path(".").glob("*.jpg")):
    descriptions[picture.name] = tensrun.run(
        MODEL, "Describe this picture in one plain sentence, for someone who can't see it.",
        images=[picture], projector=EYES, thinking=False, temperature=0, max_tokens=80,
    )
    print(picture.name, "-", descriptions[picture.name])

Path("descriptions.json").write_text(json.dumps(descriptions, indent=1), encoding="utf-8")
```

The model stays open between pictures, so the first one is the slowest.

## 4. Read receipts

`extract` reads pictures too. Leave the text empty, and describe what you want as a class. Here are three receipts to practise on:

| | | |
|---|---|---|
| ![A receipt from Fezziwig and Sons](images/receipt-1.jpg) | ![A receipt from The Mad Hatter](images/receipt-2.jpg) | ![A receipt from 221B Books](images/receipt-3.jpg) |

```python
from dataclasses import dataclass
from datetime import date
from typing import Annotated

SOURCE = "https://raw.githubusercontent.com/tenslib/tensrun-python/main/docs/images/"
receipts = [fetch(SOURCE + name, name) for name in ("receipt-1.jpg", "receipt-2.jpg", "receipt-3.jpg")]

@dataclass
class Line:
    what: str
    amount: Annotated[float, "the amount at the end of the line, negative for a discount"]

@dataclass
class Receipt:
    shop: Annotated[str, "its name alone, without what it sells or where it is"]
    bought_on: date | None
    lines: Annotated[list[Line], "the things bought and any discounts, without the totals, the cash or the change"]
    total: Annotated[float, "what there was to pay"]

for name in receipts:
    receipt = tensrun.extract(MODEL, "", Receipt, images=[name], projector=EYES)
    adds_up = abs(sum(line.amount for line in receipt.lines) - receipt.total) < 0.01
    print(f"{receipt.bought_on}  {receipt.shop:<18} {receipt.total:>7.2f}  {'adds up' if adds_up else 'DOES NOT ADD UP'}")
    for line in receipt.lines:
        print(f"     {line.what:<22} {line.amount:>7.2f}")
```

A receipt checks itself. If the lines add up to the total, the model almost certainly read every amount correctly. If they don't, look at it yourself.

But that says nothing about the date. All the amounts came out right every time I ran this, and once the second receipt was dated 1992. So the program at the
end also checks that the date is one you'd expect. Whatever you're reading, think about what you already know that could catch a mistake: a date in a certain
range, a reference number that has to be in your records, a name from a list.

## Getting better answers

- **Crop first.** The model sees a shrunken copy of the picture, so small print in the corner of a large photo is lost. A picture of just the receipt is much
  better than one of the whole table.
- **Ask for one thing at a time.** "What does the sign say?" beats "Tell me everything".
- **Don't rely on it to count,** or to say how far away something is. Small models are poor at both.
- **Try a bigger model** if it misreads things. The projector has to belong to the same model, so the two change together.

## Which models can see?

On Hugging Face, look for a repository with a file that has `mmproj` in its name. If it's in the same repository as the model, it's found for you, and you can
leave `projector` out. If it's somewhere else, as here, give its name.

| Model | Projector |
|---|---|
| `goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S` | `ggml-org/gemma-4-E2B-it-GGUF:mmproj-gemma-4-E2B-it-Q8_0.gguf` |
| `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ4_XS` | `ggml-org/gemma-4-26B-A4B-it-GGUF:mmproj-gemma-4-26B-A4B-it-Q8_0.gguf` |

## The whole program

Put your receipts in a folder called `receipts`, and this writes `receipts.csv`, with a note beside any that need a second look.

```python
import csv
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated

import tensrun

MODEL = "goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S"
EYES = "ggml-org/gemma-4-E2B-it-GGUF:mmproj-gemma-4-E2B-it-Q8_0.gguf"
SINCE = date(2026, 1, 1)      # there shouldn't be any receipts from before this


@dataclass
class Line:
    what: str
    amount: Annotated[float, "the amount at the end of the line, negative for a discount"]


@dataclass
class Receipt:
    shop: Annotated[str, "its name alone, without what it sells or where it is"]
    bought_on: date | None
    lines: Annotated[list[Line], "the things bought and any discounts, without the totals, the cash or the change"]
    total: Annotated[float, "what there was to pay"]


def read(picture):
    """A picture's row for the sheet."""
    try:
        receipt = tensrun.extract(MODEL, "", Receipt, images=[picture], projector=EYES)
    except ValueError as problem:
        return [picture.name, "", "", "", f"could not be read: {problem}"]
    wrong = []
    if abs(sum(line.amount for line in receipt.lines) - receipt.total) >= 0.01:
        wrong.append("the lines don't add up to the total")
    if receipt.bought_on is None or not SINCE <= receipt.bought_on <= date.today():
        wrong.append("look at the date")
    return [picture.name, receipt.bought_on, receipt.shop, f"{receipt.total:.2f}", ", ".join(wrong)]


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "receipts")
    pictures = sorted(p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    with open("receipts.csv", "w", newline="", encoding="utf-8") as file:
        sheet = csv.writer(file)
        sheet.writerow(["file", "date", "shop", "total", "check"])
        for picture in pictures:
            row = read(picture)
            sheet.writerow(row)
            print(*row)
    print(len(pictures), "receipts written to receipts.csv")
```
