# tensrun for Python

Run LLM models locally from Python.

```bash
pip install tensrun
```

```python
import tensrun

print(tensrun.run("qwen3 0.6", "Why is the sky blue?"))
```

If you already have the model, a few words of its name will do. It looks in the places Hugging Face, LM Studio, Ollama and others keep theirs. Give a full Hugging
Face name and it downloads the model the first time, after telling you how big it is:

```python
print(tensrun.run("goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S", "Why is the sky blue?"))      # 2.5 GB, suits most computers
```

It uses your NVIDIA graphics card if you have one, or the graphics in an Apple silicon Mac, and your processor if not. The models run inside your own Python
program, so there's nothing else to install or start. It never stops to ask you a question, and doesn't save anything from your chats.

## Tutorials

This page is the short tour. The [tutorials](https://github.com/tenslib/tensrun-python/blob/main/docs/README.md) go further, and each one ends with a whole program you can copy:

- [Getting started](https://github.com/tenslib/tensrun-python/blob/main/docs/getting-started.md), and choosing a model that suits your computer
- [See how a model works](https://github.com/tenslib/tensrun-python/blob/main/docs/how-models-work.md), with experiments to try
- [Build a chat assistant](https://github.com/tenslib/tensrun-python/blob/main/docs/chat-assistant.md) that can carry on tomorrow
- [Ask questions about your own documents](https://github.com/tenslib/tensrun-python/blob/main/docs/ask-your-documents.md)
- [Turn messages into a spreadsheet](https://github.com/tenslib/tensrun-python/blob/main/docs/text-to-spreadsheet.md)
- [Let a model use your functions](https://github.com/tenslib/tensrun-python/blob/main/docs/tools.md), and ask you first
- [Use tools that other people wrote](https://github.com/tenslib/tensrun-python/blob/main/docs/mcp.md), from MCP servers
- [Work with pictures](https://github.com/tenslib/tensrun-python/blob/main/docs/pictures.md), receipts included
- [Use it from other programs](https://github.com/tenslib/tensrun-python/blob/main/docs/serve.md), in place of OpenAI
- [Make it faster, or fit a bigger model](https://github.com/tenslib/tensrun-python/blob/main/docs/faster.md)
- [Going further with tenslib](https://github.com/tenslib/tensrun-python/blob/main/docs/going-further.md)

To try some of them in your browser, with nothing to install, [open them in Google Colab](https://github.com/tenslib/tensrun-python/blob/main/docs/colab.md).

## Chatting

```python
chat = tensrun.chat("gemma-4 e2b", system="You are a pirate.")
print(chat.say("My name is Sam."))
print(chat.say("What's my name?"))

for piece in chat.say("Tell me a story.", stream=True):     # as it's written
    print(piece, end="")
```

It remembers the conversation for you. `chat.messages` is what's been said so far, and `chat.reset()` starts again.

A model can only read so much at once, so a long conversation ends in an error, unless you say what should happen:

```python
chat = tensrun.chat("gemma-4 e2b", system="You are Mr. Toad.", when_full="forget")
```

- **`"forget"`** takes out the oldest questions and answers, and keeps the `system` message.
- **`"summary"`** has the model sum them up first. That remembers more, but it takes a moment, and it can leave things out.

Either way, `chat.forgotten` has what was taken out. For more room in the first place, use `ctx=16384` or so, if you have the memory for it.

## Pictures and data

```python
print(tensrun.run("ggml-org/Qwen3.5-0.8B-GGUF:Q8_0", "What's in this picture?", images=["cat.jpg"]))

person = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]}
print(tensrun.run("qwen3 0.6", "Sam turned 30 last week.", schema=person))      # {"name": "Sam", "age": 30}
```

- **Pictures** need a model that can see, and the file that does the seeing (its name has `mmproj` in it). If that's beside the model or in the same Hugging Face
  repository, it's found for you. If it's in another one, name it: `projector="org/name:mmproj-F16.gguf"`.
- **`schema`** makes the answer JSON that fits, ready for `json.loads`. It takes a JSON schema or a Pydantic model. The model sees it too, so there's no
  need to mention JSON in your question. For an object instead of JSON text, use `extract`:

## Text into objects

Describe what you want as a class, and `extract` finds it in a text and fills it in:

```python
from dataclasses import dataclass
import tensrun

model = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"      # 2.5 GB

@dataclass
class Person:
    name: str
    age: int | None = None
    city: str | None = None

person = tensrun.extract(model, "Alice moved to Leeds last week.", Person)
print(person)           # Person(name='Alice', age=None, city='Leeds')
print(person.city)      # Leeds
```

**If the text might not say something, add `| None` or a default.** You get that when it isn't there. With a plain `age: int` the model has to write a number, so
it makes one up.

Ask for a list to get everyone in the text, or for a `Literal` to sort texts into kinds:

```python
from typing import Literal

for person in tensrun.extract(model, "Arthur is 41, his daughter Matilda is 9, and Merlin next door has just turned 70.", list[Person]):
    print(person.name, person.age)

for message in ["The app closes when I open it.", "Can I pay by card?", "I want my money back."]:
    print(tensrun.extract(model, message, Literal["bug", "question", "refund"]))      # bug, question, refund
```

Classes can hold other classes, lists and dates. The model sees the names of your fields, so clear ones help. Where a name isn't enough, say more with `Annotated`:

```python
from datetime import date
from typing import Annotated

@dataclass
class Item:
    name: str
    quantity: int
    price: Annotated[float, "for one"]

@dataclass
class Order:
    customer: str
    placed: date
    items: list[Item]
    express: bool = False

email = """Hello, it's Mr. Toad! On 3 November 2026 I ordered two pairs of driving goggles at 24.50 each and a
road map for 3.99. I paid extra for next-day delivery, and I can hardly wait."""

order = tensrun.extract(model, email, Order)
print(order.customer, order.placed, order.express)      # Mr. Toad 2026-11-03 True
print(sum(item.quantity * item.price for item in order.items))      # 52.99
```

- **Pydantic** models work too, with their own checks, and so do `TypedDict`s.
- **Pictures** work with a model that can see: `tensrun.extract(model, "", Receipt, images=["receipt.png"])`.
- **`system`** is for anything else the model should know, such as `system="Prices are in euros."`
- **If the answer doesn't fit** or is cut off, you get a `ValueError`, never a half-filled object.
- **What fits can still be wrong**, more often with small models, so check anything that matters.
- **Reasoning is off** here, even for models that usually think first, as it's much slower. If a text is hard to follow, try `thinking=True`.

## Tools

A model can't see your disk or your calendar, but it can call your Python functions:

```python
import shutil
import tensrun

def free_space(folder: str) -> str:
    """How much disk space is free on the drive that a folder is on."""
    return f"{shutil.disk_usage(folder).free / 1e9:.0f} GB"

model = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"      # 2.5 GB, good at using tools
print(tensrun.run(model, "How much disk space is left on the drive of /home?", tools=[free_space]))
```

The name, the docstring and the type hints tell the model all it needs, so choose them well. Every parameter needs a hint: `str`, `int`, `float`, `bool`, `list`, `dict`,
`Literal`, `Enum`, `Path`, dataclasses, `TypedDict` and Pydantic models all work, and `Annotated[int, "1 to 7"]` says more about one. Return text, or anything that can be
written as JSON.

A chat takes them too, and an object's methods are fine:

```python
class Shopping:
    def __init__(self):
        self.list: dict[str, int] = {}

    def add(self, item: str, count: int = 1) -> None:
        """Puts something on the shopping list."""
        self.list[item] = self.list.get(item, 0) + count

    def items(self) -> dict[str, int]:
        """What is on the shopping list, and how many of each."""
        return self.list

shopping = Shopping()
chat = tensrun.chat(model, tools=[shopping.add, shopping.items])
chat.say("Put milk and six eggs on my shopping list.")
print(shopping.list)                                          # {'milk': 1, 'eggs': 6}
print(chat.say("What's on it now?"))
```

To see what it does as it does it, use `steps` in place of `say`:

```python
for step in chat.steps("Put bread on it too."):
    match step:
        case str():                 print(step, end="")       # the answer, as it's written
        case tensrun.ToolCall():    print(f"[{step}]")        # [add(count=1, item='bread')]
        case tensrun.ToolResult():  print(step.error or "done")
```

**Don't trust what a model asks for.** It can misread you, or follow instructions hidden in a web page or a file a tool gave it. Every function you put in `tools` may be
called, with any arguments that fit its hints. So check them in the function, and use `allow` to say no before a call is made:

```python
from pathlib import Path
from typing import Annotated

downloads = Path.home() / "Downloads"

def list_files(pattern: Annotated[str, "such as *.log"]) -> list[str]:
    """The names of the files in the downloads folder."""
    return [f.name for f in downloads.glob(pattern)]

def delete_file(name: str) -> None:
    """Deletes a file from the downloads folder."""
    (downloads / Path(name).name).unlink()

chat = tensrun.chat(model, tools=[list_files, delete_file], allow=lambda call: call.name == "list_files")
print(chat.say("Delete old.log from my downloads."))          # it isn't deleted
```

`allow` gets the call (`call.name`, `call.arguments`) and returns `True` or `False`. The model is told if you said no. In a terminal, you could ask yourself:
`allow=lambda call: input(f"{call}? [y/N] ") == "y"`.

If a function raises an exception, the model is told and can try something else. `raise_tool_errors=True` raises it in your program instead. A model that keeps asking for
tools without answering is stopped after 20 rounds with `tensrun.TooManyRounds` (`max_rounds` changes that). Small models vary a lot in how well they use tools, so if yours
doesn't, try another. `schema` can't be used together with tools, but `extract` can: it finds things out first, and then fills in your object.

```python
@dataclass
class Space:
    folder: str
    gigabytes: float

print(tensrun.extract(model, "How much disk space is left on the drive of /home?", Space, tools=[free_space]))
```

Tools don't have to be yours. [MCP](https://modelcontextprotocol.io) servers share theirs with any program, and `mcp` gives you them as functions
(`pip install "tensrun[mcp]" mcp-server-time` for this one):

```python
with tensrun.mcp("python -m mcp_server_time") as clock:
    print(tensrun.run(model, "What time is it in Tokyo?", tools=clock.tools))
```

A server is somebody's program, running on your computer, so only use ones you trust.

## What's in it

| | |
|---|---|
| `run(model, prompt)` | ask one thing and get the answer as text |
| `chat(model, system=None, tools=[])` | a conversation: `say()`, `steps()`, `messages`, `forgotten`, `reply`, `reset()` |
| `arun`, `asay()`, `asteps()` | `run`, `say()` and `steps()` for [`async` programs](https://github.com/tenslib/tensrun-python/blob/main/docs/async.md) |
| `extract(model, text, Person, tools=[])` | get what a text says, or what tools find out, as an object of your own class |
| `mcp("command")` | connect to an MCP server: its `tools`, one by name (`server["name"]`), `close()` |
| `serve(model, host="127.0.0.1", port=8080)` | gives other programs OpenAI's API, and you a page to chat on. `with tensrun.serve(...) as server:` stops it at the end, and `server.wait()` keeps it going until Ctrl-C |
| `embed(model, text, numpy=False)`, `rerank(model, query, documents)` | for searching by meaning, with models made for it. `numpy=True` gives you an array, which is much quicker to search when there are many |
| `models(search="")` | the models on your computer: `name`, `path`, `size`, `quant` |
| `pull(name)` | download a model from Hugging Face without running it, or bring yours up to date |
| `devices()` | your graphics cards and processor, the one a model would use first: `id` (for `device=`), `name`, `memory`, `free` |
| `load(model)`, `unload()` | the model itself (see below), and freeing the memory |

- **Model names** can be a few words (`"qwen3 0.6"`), a Hugging Face name (`"org/name:Q4_K_M"`), a file or a folder. If your words fit more than one model, the
  error lists them. Only a full Hugging Face name ever downloads anything, and only if you don't have it. `download=False` stops that too.
- **Settings** go in the same call: `tensrun.run(model, prompt, temperature=0.2, max_tokens=300, thinking=False)`, and OpenAI's others, such as `seed` and `stop`.
  Settings for the model work too, by the names the tensrun program uses: `device="cpu"`, `ctx=8192`, `gpu_memory=6`, `mode="exact"`. If you misspell one,
  it tells you.
- **Models stay open** between calls, so only the first one is slow. When you ask for a different model, it takes the last one's place. Models for `embed` and
  `rerank` are kept separately, so you can search with one and answer with another.
- **If something goes wrong** you get `tensrun.ModelNotFound` for a name, or tenslib's errors (`tensrun.RequestError`, `tensrun.TenslibError`).

## Using it with tenslib

[tenslib](https://pypi.org/project/tenslib/) is the library that does the work here. It gives you everything a model can do, and you can use the
two together. `load` gives you an ordinary `tenslib.Model`, and every function here takes one in place of a name:

```python
model = tensrun.load("qwen3 0.6")
reply = model.chat([{"role": "user", "content": "Why is the sky blue?"}])     # tenslib
print(reply.content, reply.usage)
print(tensrun.run(model, "Why is the sky red at sunset?"))                    # tensrun, the same model
```

So start here, and use tenslib directly for the parts that need more.

## The tensrun program

There's also a [tensrun program](https://github.com/goldnode/tensrun) for the terminal, and the functions here are named after its commands. This package doesn't include it or need
it, and doesn't add a `tensrun` command. If you have both, they find the same models.

It needs Python 3.11 or later. It's a spare time project, so if something doesn't work, please
[tell me](https://github.com/tenslib/tensrun-python/issues).

## Working on it

`make check` runs the tests, with a tiny model they write themselves.

## Licence

Copyright (c) 2026-2027 Nick Reynolds (goldnode) and contributors.

Licensed under either of the Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/tenslib/tensrun-python/blob/main/LICENSE-APACHE)) or the MIT licence
([LICENSE-MIT](https://github.com/tenslib/tensrun-python/blob/main/LICENSE-MIT)), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
