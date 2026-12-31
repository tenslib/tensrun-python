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

## What's in it

| | |
|---|---|
| `run(model, prompt)` | ask one thing and get the answer as text |
| `chat(model, system=None)` | a conversation: `say()`, `messages`, `reply`, `reset()` |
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

[tenslib](https://pypi.org/project/tenslib/) is the library that does the work here. It gives you everything a model can do, such as tools and JSON answers, and you can use the
two together. `load` gives you an ordinary `tenslib.Model`, and every function here takes one in place of a name:

```python
model = tensrun.load("qwen3 0.6")
reply = model.chat([{"role": "user", "content": "Is it raining in Paris?"}], tools=[...])     # tenslib
print(tensrun.run(model, "And in one word?"))                                                # tensrun, the same model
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
