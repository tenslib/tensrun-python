# tensrun for Python

Run AI models on your own computer from Python, the easy way.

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

## Chatting

```python
chat = tensrun.chat("gemma-4 e2b", system="You are a pirate.")
print(chat.say("My name is Sam."))
print(chat.say("What's my name?"))

for piece in chat.say("Tell me a story.", stream=True):     # as it's written
    print(piece, end="")
```

It remembers the conversation for you. `chat.messages` is what's been said so far, and `chat.reset()` starts again.

## Pictures and data

```python
print(tensrun.run("ggml-org/Qwen3.5-0.8B-GGUF:Q8_0", "What's in this picture?", images=["cat.jpg"]))

person = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]}
print(tensrun.run("qwen3 0.6", "Sam turned 30 last week.", schema=person))      # {"name": "Sam", "age": 30}
```

- **Pictures** need a model that can see, and the file that does the seeing (its name has `mmproj` in it). If that's beside the model or in the same Hugging Face
  repository, it's found for you. If it's in another one, name it: `projector="org/name:mmproj-F16.gguf"`.
- **`schema`** makes the answer JSON that fits, ready for `json.loads`. It takes a JSON schema or a Pydantic model.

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
doesn't, try another. `schema` can't be used together with tools.

## What's in it

| | |
|---|---|
| `run(model, prompt)` | ask one thing and get the answer as text |
| `chat(model, system=None, tools=[])` | a conversation: `say()`, `steps()`, `messages`, `reply`, `reset()` |
| `serve(model, host="127.0.0.1", port=8080)` | gives other programs OpenAI's API, and you a page to chat on. `with tensrun.serve(...) as server:` stops it at the end, and `server.wait()` keeps it going until Ctrl-C |
| `embed(model, text)`, `rerank(model, query, documents)` | for searching by meaning, with models made for it |
| `models(search="")` | the models on your computer: `name`, `path`, `size`, `quant` |
| `pull(name)` | download a model from Hugging Face without running it, or bring yours up to date |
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

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of the Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/tenslib/tensrun-python/blob/main/LICENSE-APACHE)) or the MIT licence
([LICENSE-MIT](https://github.com/tenslib/tensrun-python/blob/main/LICENSE-MIT)), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
