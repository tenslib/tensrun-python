# Going further with tenslib

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/going-further.ipynb)

`tensrun` is the short way to do common things. Underneath is [tenslib](https://pypi.org/project/tenslib/), which does the work and gives you every detail: the
reasoning as it's written, exact token counts, your own rules for what may be written. You already have it, and the two work together. This page shows what it
adds, and ends with a program that sums up a whole book.

**You'll need** `pip install tensrun`, and 2.5 GB of space for the model, which downloads the first time.

## 1. The model itself

```python
import tensrun

model = tensrun.load("goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S")
print(model.info["device"], "-", model.info["context"], "tokens of context")
```

`load` finds or downloads the model and gives you a `tenslib.Model`. Every function in `tensrun` takes it in place of a name.

## 2. Everything about a reply

`model.chat` takes a list of messages, as OpenAI's API does, and gives you a `Reply`:

```python
THINK = {"enable_thinking": True}
DONT_THINK = {"enable_thinking": False}

reply = model.chat([{"role": "user", "content": "What is 17 times 23?"}], max_tokens=1000, chat_template_kwargs=THINK)

print("Answer:   ", reply.content)
print("Reasoning:", reply.reasoning[:80].replace("\n", " "), "...")
print("Stopped:  ", reply.finish_reason)
print("Tokens:   ", reply.usage["prompt_tokens"], "read,", reply.usage["completion_tokens"], "written")
print("Speed:    ", round(reply.timings["predicted_per_second"]), "tokens a second")
```

`chat_template_kwargs` is what `thinking=True` is called here. Models that can reason have their own habits about when to, so say which you want.

Check `finish_reason` in any program that matters. `"stop"` means the model finished, and `"length"` means it was cut off.

Unlike `tensrun.chat`, this remembers nothing. You keep the list of messages, and send all of it each time.

## 3. Watch it think

With `stream=True` you get pieces, and each says what kind it is:

```python
with model.chat("Is 91 a prime number?", stream=True, max_tokens=1000, chat_template_kwargs=THINK) as stream:
    kind = None
    for piece in stream:
        if piece.kind != kind:
            kind = piece.kind
            print(f"\n[{kind}]")
        print(piece.text, end="", flush=True)
print("\n\nWritten:", stream.reply.usage["completion_tokens"], "tokens")
```

The kinds are `"reasoning"`, `"answer"` and `"tool_call"`. Leaving the `with` block stops the model, even in the middle.

## 4. Teach it by example

Since the list of messages is yours, you can put words in the model's mouth. Two made-up exchanges often teach a style better than a paragraph of instructions:

```python
examples = [
    ("The meeting has been moved to three o'clock.", "Meeting now 3pm."),
    ("Please remember to bring your passport when you come on Thursday.", "Thursday: bring passport."),
]
messages = [{"role": "system", "content": "Shorten each message."}]
for long, short in examples:
    messages += [{"role": "user", "content": long}, {"role": "assistant", "content": short}]
messages.append({"role": "user", "content": "The plumber rang to say that he can't come today, but he'll be here on Monday morning."})

print(model.chat(messages, temperature=0, chat_template_kwargs=DONT_THINK).content)
```

## 5. Count tokens

Models read and write in tokens, which are words or pieces of words. Everything that has a limit is counted in them, so it's worth counting them yourself:

```python
tokenizer = model.tokenizer

text = "Mr. Toad has a canary-yellow caravan."
tokens = tokenizer.encode(text, add_special=False)
print(len(text.split()), "words,", len(tokens), "tokens:", [tokenizer.decode([token]) for token in tokens])
```

Here's a function that cuts a long text into parts of a certain number of tokens, between paragraphs:

```python
import re

def parts(text, size):
    """The text in parts of whole paragraphs, each of at most about `size` tokens."""
    found, part, used = [], [], 0
    for paragraph in re.split(r"\n\s*\n", text):
        tokens = len(tokenizer.encode(paragraph, add_special=False)) + 1
        if part and used + tokens > size:
            found.append("\n\n".join(part))
            part, used = [], 0
        part.append(paragraph)
        used += tokens
    return [*found, "\n\n".join(part)]

sample = "\n\n".join(f"Paragraph {n} has a few words in it." for n in range(100))
print([len(tokenizer.encode(part)) for part in parts(sample, 300)])
```

To use a tokenizer without opening the model, for instance to count tokens in a web server, there's `tenslib.tokenizer.Tokenizer.open("model.gguf")`. It opens
in a moment.

## 6. Say exactly what may be written

`extract` and `schema` hold the model to JSON. With a grammar you can hold it to anything you can describe. This one only allows a colour, as web pages write
them:

```python
COLOUR = '''
root ::= "#" hex hex hex hex hex hex
hex  ::= [0-9A-F]
'''
for thing in ["a ripe lemon", "the sea on a sunny day", "a brick"]:
    reply = model.chat(f"What colour is {thing}? Answer as a hex code.", grammar=COLOUR, temperature=0, chat_template_kwargs=DONT_THINK)
    print(f"{reply.content}  {thing}")
```

What comes back will always have the right form. That doesn't make it the right answer: when I used a grammar for times of day, "ten past nine" came back as
10:10. Grammars are in the GBNF format, which has [its own guide](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md).

## 7. In a web server or a window

The model works while Python waits, but it doesn't hold Python up, so other threads carry on. With `asyncio`, hand it to a thread:

```python
import asyncio

async def answer(question):
    reply = await asyncio.to_thread(model.chat, question, max_tokens=60, chat_template_kwargs=DONT_THINK)
    return reply.content

async def main():
    working = asyncio.create_task(answer("Name a river in France."))
    while not working.done():
        print("still here...")
        await asyncio.sleep(0.2)
    print(working.result())

asyncio.run(main())
```

One model answers one question at a time. If two arrive together, the second waits for the first.

tensrun's own functions have `async` twins, which can also be stopped halfway: see [using it in an async program](async.md).

## 8. When it says no

```python
import tenslib

try:
    model.chat("Hello", temperature="warm")
except tenslib.RequestError as error:
    print(error.status, error.type, "-", error)
```

`RequestError` is for a request the model can't take, and it's a kind of `ValueError`. Look at `error.type` to tell them apart in a program:
`"exceed_context_size_error"` is the one you'll meet, when a text is too long.

## The whole program

A book is far too long for a small model to read at once. So sum up each part, and then sum up the summaries. This does *Alice's Adventures in Wonderland*, and
writes the summary of each part as it goes. It takes about a minute on a Mac, and several without a graphics card.

Read the result with some care. Mine was right about nearly everything, and then said that Alice is "thrown by her sister" at the end, when really she wakes up
with her head in her sister's lap. A bigger model makes fewer of these.

```python
import re
import sys
import urllib.request
from pathlib import Path

import tensrun

MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"
PART = 5000      # tokens


def parts(text, size, tokenizer):
    """The text in parts of whole paragraphs, each of at most about `size` tokens."""
    found, part, used = [], [], 0
    for paragraph in re.split(r"\n\s*\n", text):
        tokens = len(tokenizer.encode(paragraph, add_special=False)) + 1
        if part and used + tokens > size:
            found.append("\n\n".join(part))
            part, used = [], 0
        part.append(paragraph)
        used += tokens
    return [*found, "\n\n".join(part)]


def write(model, text, task):
    """The model's answer, shown as it's written."""
    request = {"max_tokens": 600, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    with model.chat(f"{text}\n\n{task}", stream=True, **request) as stream:
        for piece in stream:
            print(piece.text, end="", flush=True)
    print("\n")
    return stream.reply.content


def read_book():
    book = Path("alice.txt")
    if not book.exists():
        urllib.request.urlretrieve("https://www.gutenberg.org/cache/epub/11/pg11.txt", book)
    return book.read_text(encoding="utf-8-sig").split("***")[2]


if __name__ == "__main__":
    text = Path(sys.argv[1]).read_text(encoding="utf-8") if len(sys.argv) > 1 else read_book()
    model = tensrun.load(MODEL)
    pieces = parts(text, PART, model.tokenizer)
    summaries = []
    for number, piece in enumerate(pieces, 1):
        print(f"--- part {number} of {len(pieces)}")
        summaries.append(write(model, piece, "Sum up what happens in this part of the story in about 80 words. Use only what it says."))
    print("--- the whole thing")
    write(model, "\n\n".join(summaries), "These are summaries of the parts of one story, in order. Tell the whole story in about 200 words.")
```
