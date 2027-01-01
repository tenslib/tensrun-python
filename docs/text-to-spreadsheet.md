# Turn messages into a spreadsheet

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/text-to-spreadsheet.ipynb)

This page takes a pile of messages sent to a small shop and turns them into a CSV file you can open in any spreadsheet: who wrote, what about, which order, and
what needs doing. Then it does the same for a whole chapter of a book.

**You'll need** `pip install tensrun`, and 2.5 GB of space for the model, which downloads the first time.

## 1. Some messages

Yours would come from a mailbox, a form or a folder of files. These are made up:

```python
MESSAGES = [
    "Good morning. Order 1041 arrived today but one of the two lanterns is cracked. Could you send another? Phileas Fogg",
    "Do you deliver to Misselthwaite Manor in Yorkshire, and how long does it take? Mary Lennox",
    "Sherlock Holmes, 221B Baker Street. Three magnifying glasses at 12.50 each, please. I must have them by 8 January 2027.",
    "The teapot is lovely! I think I paid twice for order 1038, though. Could you send one payment back? Anne Shirley",
    "Hi! Please cancel order 1044, I've changed my mind. Thanks, Alice",
    "A spyglass at 30.00, two maps at 4.50 each and a brass compass at 22.00, for Captain Nemo. No hurry.",
    "The garden seeds came up beautifully, thank you so much! Mary Lennox",
]
```

## 2. Sort them

Give `extract` the choices, and it picks one for each message:

```python
from typing import Literal
import tensrun

MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"

Kind = Literal["order", "problem", "refund", "cancel", "question", "thanks"]

for message in MESSAGES:
    print(tensrun.extract(MODEL, message, Kind), "<-", message[:60])
```

```text
problem <- Good morning. Order 1041 arrived today but one of the two la
question <- Do you deliver to Misselthwaite Manor in Yorkshire, and how 
order <- Sherlock Holmes, 221B Baker Street. Three magnifying glasses
refund <- The teapot is lovely! I think I paid twice for order 1038, t
```

The model can only answer with one of those words, so there's nothing to tidy up afterwards. The words themselves are all it knows about your categories, so
choose ones that say what they mean.

## 3. Get the details

For more than one thing at a time, describe what you want as a class:

```python
from dataclasses import dataclass
from typing import Annotated

@dataclass
class Message:
    sender: str | None
    kind: Kind
    order_number: int | None
    to_do: Annotated[str | None, "what we should do about it, in a few words, or null if nothing"]
    urgent: Annotated[bool, "they say they need it soon, or are angry"]

rows = [tensrun.extract(MODEL, message, Message) for message in MESSAGES]
for row in rows:
    print(row)
```

```text
Message(sender='Phileas Fogg', kind='problem', order_number=1041, to_do='Send another lantern', urgent=False)
Message(sender='Mary Lennox', kind='question', order_number=None, to_do='Check delivery availability and time', urgent=False)
Message(sender=None, kind='order', order_number=None, to_do='Order three magnifying glasses', urgent=True)
```

- **Names matter.** The model reads `order_number`, and knows what to look for. With `n`, it would have to guess.
- **`| None` means "if it's there".** Mary Lennox doesn't give an order number, and you get `None`. With a plain `int` the model would have to make one up.
- **`Annotated`** is for what a name can't say.

One thing went wrong there. Sherlock Holmes has no name in his row, because he put it at the start of his message and not at the end, where people usually sign.
This is the normal way of working: try it, see what's missed, and say a little more.

```python
@dataclass
class Message:
    sender: Annotated[str | None, "the name of the person who wrote it, or who the order is for"]
    kind: Kind
    order_number: int | None
    to_do: Annotated[str | None, "what we should do about it, in a few words, or null if nothing"]
    urgent: Annotated[bool, "they say they need it soon, or are angry"]

rows = [tensrun.extract(MODEL, message, Message) for message in MESSAGES]
print([row.sender for row in rows])
```

```text
['Phileas Fogg', 'Mary Lennox', 'Sherlock Holmes', 'Anne Shirley', 'Alice', 'Captain Nemo', 'Mary Lennox']
```

## 4. Write the spreadsheet

```python
import csv
from dataclasses import asdict, fields

with open("messages.csv", "w", newline="", encoding="utf-8") as file:
    sheet = csv.DictWriter(file, [field.name for field in fields(Message)] + ["message"])
    sheet.writeheader()
    for message, row in zip(MESSAGES, rows):
        sheet.writerow({**asdict(row), "message": message})

print(open("messages.csv", encoding="utf-8").read())
```

Keep the message itself in the last column. When something looks odd, you can see why without hunting for it.

## 5. Lists and amounts

Classes can hold other classes, so an order can have any number of items:

```python
from datetime import date

@dataclass
class Item:
    name: str
    price: Annotated[float, "for one"]
    quantity: int = 1

@dataclass
class Order:
    customer: str
    items: list[Item]
    needed_by: date | None = None

for message, row in zip(MESSAGES, rows):
    if row.kind == "order":
        order = tensrun.extract(MODEL, message, Order)
        total = sum(item.quantity * item.price for item in order.items)
        print(f"{order.customer}: {total:.2f}, needed by {order.needed_by}")
        for item in order.items:
            print(f"   {item.quantity} x {item.name} at {item.price:.2f}")
```

The adding up is done in Python and not by the model. Let it read, and do the sums yourself: that way they're always right.

## 6. Don't trust it blindly

What you get back always has the right shape, but it can still be wrong. Your program knows things the model doesn't, so put them in the class. If a check
fails, `extract` raises a `ValueError`:

```python
@dataclass
class Checked(Message):
    def __post_init__(self):
        if self.order_number is not None and not 1000 <= self.order_number <= 9999:
            raise ValueError(f"{self.order_number} is not one of our order numbers")
        if self.kind in ("refund", "cancel") and self.order_number is None:
            raise ValueError(f"a {self.kind} needs an order number")

def read(message):
    """A message's row, or None if a person should look at it."""
    try:
        row = tensrun.extract(MODEL, message, Checked)
    except ValueError as problem:
        print("Look at this one:", message, "\n  ", problem)
        return None
    if row.order_number is not None and str(row.order_number) not in message:
        print("Look at this one:", message, "\n  ", row.order_number, "isn't in it")
        return None
    return row

print(read("Please cancel order 1044. Alice"))
print(read("Could I have my money back, please? Anne Shirley"))
```

The last check is the best kind: an order number has to be in the message, so look for it there. Names, dates and amounts can often be checked the same way.

Before you use this on thousands of messages, do 20 by hand and compare. That's the best way to find out how far you can trust it.

## Longer texts

A model can only take in so much at once, and small ones start missing things well before that. So give it a long text in pieces, and put the results together
yourself. Here are the characters in a chapter of *Alice's Adventures in Wonderland*:

```python
import re
import urllib.request
from pathlib import Path

book = Path("alice.txt")
if not book.exists():
    urllib.request.urlretrieve("https://www.gutenberg.org/cache/epub/11/pg11.txt", book)
text = book.read_text(encoding="utf-8-sig").split("***")[2]
chapters = re.split(r"\nCHAPTER [IVX]+\.\n", text)
tea_party = chapters[7]
print(tea_party[:60].strip())

def parts(text, size=3000):
    """The text in parts of whole paragraphs, of about `size` characters."""
    found, part = [], ""
    for paragraph in re.split(r"\n\s*\n", text):
        if part and len(part) + len(paragraph) > size:
            found.append(part)
            part = ""
        part += paragraph + "\n\n"
    return [*found, part]

class_note = "Only people and animals who speak or do something here."
seen = {}
for part in parts(tea_party):
    for name in tensrun.extract(MODEL, part, list[str], system=f"List the names of the characters. {class_note}"):
        seen[name] = seen.get(name, 0) + 1
print(seen)
```

The number says how many parts each one turned up in, which is a useful clue: something found once in a long text is more likely to be a mistake.

Here `system` says what to look for, because a plain `list[str]` can't.

## When it gets things wrong

- **Read the class as if you'd never seen it.** If you couldn't fill it in from the message, neither can the model. Rename a field, or add a few words with
  `Annotated`.
- **Ask for less at once.** Two small classes often do better than one with fifteen fields.
- **Try `thinking=True`.** It's much slower, but helps when the answer has to be worked out and isn't just sitting there in the text.
- **Try a larger model.** Everything else stays the same.

## The whole program

```python
import csv
from dataclasses import asdict, dataclass, fields
from typing import Annotated, Literal

import tensrun

MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"

MESSAGES = [
    "Good morning. Order 1041 arrived today but one of the two lanterns is cracked. Could you send another? Phileas Fogg",
    "Do you deliver to Misselthwaite Manor in Yorkshire, and how long does it take? Mary Lennox",
    "The teapot is lovely! I think I paid twice for order 1038, though. Could you send one payment back? Anne Shirley",
    "Hi! Please cancel order 1044, I've changed my mind. Thanks, Alice",
]


@dataclass
class Message:
    sender: Annotated[str | None, "the name of the person who wrote it, or who the order is for"]
    kind: Literal["order", "problem", "refund", "cancel", "question", "thanks"]
    order_number: int | None
    to_do: Annotated[str | None, "what we should do about it, in a few words, or null if nothing"]
    urgent: Annotated[bool, "they say they need it soon, or are angry"]


def read(message):
    """A message's row for the sheet, with a note where a person should look at it."""
    try:
        row = asdict(tensrun.extract(MODEL, message, Message))
    except ValueError as problem:
        return {"message": message, "check": str(problem)}
    number = row["order_number"]
    check = f"{number} is not in the message" if number is not None and str(number) not in message else ""
    return {**row, "message": message, "check": check}


if __name__ == "__main__":
    with open("messages.csv", "w", newline="", encoding="utf-8") as file:
        sheet = csv.DictWriter(file, [field.name for field in fields(Message)] + ["message", "check"])
        sheet.writeheader()
        for message in MESSAGES:
            sheet.writerow(read(message))
    print("Written to messages.csv")
```
