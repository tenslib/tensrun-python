# Use it in an async program

Chat bots, web servers and many other programs are written with Python's `async`, so that they can look after lots of people at once. This page shows how to ask a
model from one without holding everybody up. If you don't use `async`, you don't need any of this.

**You'll need** `pip install tensrun`, and 2.5 GB of space for the model, which downloads the first time.

## 1. Put an a in front

`run`, `say` and `steps` each have a twin for `async` programs: `arun`, `asay` and `asteps`. They take the same things.

```python
import asyncio
import tensrun

MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"

async def kettle():
    for minute in range(1, 4):
        await asyncio.sleep(1)
        print(f"(the kettle has been on for {minute})")

async def tea():
    answer, _ = await asyncio.gather(
        tensrun.arun(MODEL, "What goes well with tea? One sentence.", thinking=False),
        kettle(),
    )
    print(answer)

asyncio.run(tea())
```

The kettle carries on while the model thinks about biscuits. In a notebook, where `async` is always on, write `await tea()` in place of the last line.

## 2. Print it as it's written

```python
async def picnic():
    chat = tensrun.chat(MODEL, thinking=False)
    async for piece in chat.asay("Write two lines about a picnic.", stream=True):
        print(piece, end="", flush=True)
    print()

asyncio.run(picnic())
```

It's the same `chat` as everywhere else, and you can use `say` and `asay` on one conversation.

## 3. Don't wait for ever

```python
async def story():
    chat = tensrun.chat(MODEL, thinking=False)
    try:
        async with asyncio.timeout(3):
            print(await chat.asay("Write a very long story about a picnic."))
    except TimeoutError:
        print("That was taking too long.")
    print(len(chat.messages), "messages remembered")

asyncio.run(story())
```

When a task is cancelled, which is what a timeout does, the model stops. The question isn't remembered, so you can carry on as if you hadn't asked.

## 4. Give it async functions

A [tool](tools.md) can be an `async` function. It runs along with the rest of your program, so it can use the connections you already have open:

```python
async def river_level(place: str) -> str:
    """How high the river is at a place, and whether it is safe to row."""
    await asyncio.sleep(0.5)            # asking a website would go here
    return f"At {place} the river is 0.8 metres high. That is safe for rowing."

async def rowing():
    chat = tensrun.chat(MODEL, tools=[river_level], thinking=False)
    print(await chat.asay("Can we row at Henley today?"))

asyncio.run(rowing())
```

- **Ordinary functions work too.** They run on a thread beside your program, so a slow one doesn't hold it up. They can't be stopped halfway, so if you cancel, it
  waits for the one that's running.
- **`allow` can be `async` as well.** So a bot can ask somebody, and wait for them to press a button.
- **The ordinary `say` takes `async` functions too**, if you only have the one.

## 5. Answer on a web page

This uses [FastAPI](https://fastapi.tiangolo.com): `pip install fastapi uvicorn`. Save it as `web.py`:

```python
import tensrun
from fastapi import FastAPI

MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"
tensrun.load(MODEL)         # now, and not when the first person asks
app = FastAPI()

@app.get("/ask")
async def ask(question: str):
    return {"answer": await tensrun.arun(MODEL, question, thinking=False, max_tokens=200)}
```

Start it with `uvicorn web:app`, and open <http://127.0.0.1:8000/ask?question=What+floats+better,+a+cork+or+a+pebble>.

If you only want OpenAI's API for other programs to use, [`serve`](serve.md) does that already.

## Good to know

- **A model answers one question at a time.** When two people ask at once, the second waits for the first, and the rest of your program goes on. `max_tokens` keeps
  one long answer from holding up the others.
- **Questions to one `chat` take turns**, in the order you asked them. Give each person a `chat` of their own.
- **Opening a model takes a while**, and `tensrun.chat(...)` and `tensrun.load(...)` wait for it. Do it as your program starts, or with
  `await asyncio.to_thread(tensrun.load, MODEL)`. `arun` doesn't hold anything up.
- **For `extract`, `embed` and `rerank`**, use a thread: `await asyncio.to_thread(tensrun.extract, MODEL, text, Person)`.
