# Make it faster, or fit a bigger model

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/faster.ipynb)

How fast a model runs depends mostly on two things: how big it is, and whether all of it fits in your graphics card's memory. This page shows how to measure
what you have, and what to change. The first three changes cost nothing.

**You'll need** `pip install tensrun`, and 2.5 GB of space for the model, which downloads the first time.

## 1. Measure first

```python
import tensrun

MODEL = "goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S"
STORY = "The lighthouse keeper climbed the stairs, counting each one aloud, as he had every night for forty years. " * 200

def speed(model, **options):
    """Opens a model with these options, and says how fast it reads and writes and what memory it takes."""
    tensrun.unload()                        # or it may use the model as it was last opened
    opened = tensrun.load(model, **options)
    opened.chat("Hello", max_tokens=5)      # the first one is always slower
    reply = opened.chat(STORY + "\nWhat is this about?", max_tokens=100, chat_template_kwargs={"enable_thinking": False})
    memory = opened.info["memory"]["model"]
    gigabytes = (memory["weights_gpu"] + memory["weights_cpu"] + memory["cache"]) / 1e9
    print(f"{opened.info['device']}: reads {reply.timings['prompt_per_second']:.0f} tokens a second, "
          f"writes {reply.timings['predicted_per_second']:.0f}, takes {gigabytes:.1f} GB  {options or ''}")

speed(MODEL)
```

There are two speeds. Reading is how fast it gets through what you give it, and matters for long texts. Writing is how fast the answer appears. People read at
about 5 tokens a second, so for a chat anything over 15 feels quick.

If `device` says `cpu` and you have an NVIDIA card, sort that out before anything else: update the card's driver.

## 2. Ask for less

The quickest tokens are the ones that are never written:

```python
import time

def timed(what, **settings):
    started = time.time()
    chat = tensrun.chat(MODEL, temperature=0, **settings)
    chat.say("Is a tomato a fruit?")
    print(f"{what:<28} {time.time() - started:5.1f} s, {chat.reply.usage['completion_tokens']} tokens")

timed("thinking first", thinking=True)
timed("not thinking", thinking=False)
timed("told to be short", thinking=False, system="Answer in one short sentence.")
```

On a computer with no graphics card, those took me 36, 22 and 3 seconds.

Being told to keep it short works better than `max_tokens`, which just cuts the answer off.

## 3. Put what stays the same first

A model remembers how the last conversation began. If the next one begins the same way, it carries on from there and doesn't read that part again. So when you
ask several things about one text, put the text first and the question last:

```python
def ask(prompt):
    started = time.time()
    chat = tensrun.chat(MODEL, thinking=False, temperature=0, max_tokens=30)
    chat.say(prompt)
    print(f"{time.time() - started:5.1f} s, {chat.reply.usage['prompt_tokens_details']['cached_tokens']} tokens didn't need reading")

print("The question first:")
ask(f"Who is in this story? {STORY}")
ask(f"Where does it happen? {STORY}")
print("The text first:")
ask(f"{STORY} Who is in this story?")
ask(f"{STORY} Where does it happen?")
```

Without a graphics card, the second question took me 29 seconds the first way and 3 seconds the other. For long texts this is the biggest saving there is, and
it's only a matter of order. If your program goes back and forth between several conversations, `prompt_cache=2` gives it 2 GiB to remember the others with.

## 4. Choose the right file

Most models come in several files, and the smaller ones are faster because there's less to get through. The letters and numbers say how hard it's been squeezed:
`Q8_0` hardly at all, `Q4_K_M` is the usual choice, and below `Q3` you start to notice.

If you have to choose, a bigger model squeezed harder is often better than a smaller one that's been left alone. But whatever you choose should fit on the card,
which brings us to memory.

## 5. What takes the memory

There's the model, and there's its context, which is the room for the conversation:

```python
for context in (4096, 32768):
    memory = tensrun.load(MODEL, ctx=context).info["memory"]["model"]
    print(f"ctx={context:<6} model {(memory['weights_gpu'] + memory['weights_cpu']) / 1e9:.1f} GB, context {memory['cache'] / 1e9:.2f} GB")
```

Gemma 4 needs very little for its context. Many other models need several times as much, so look at this before you ask for a long one. If you don't say, you
get 8192, or less if the model or your card can't take that.

## 6. A model that's bigger than your card

It still runs. What doesn't fit goes in the computer's own memory, and you don't have to set anything. Two things help:

- **`gpu_memory=6`** uses at most 6 GiB of the card for the model, and leaves the rest for your games, your screen or another model.
- **A mixture of experts** suits this best. These models (`A4B` or `A3B` in the name, or "MoE") only use a small part of themselves for each word. With an
  NVIDIA card, the parts in use are kept on the card, and the rest wait in the computer's memory.

This is `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ3_XXS`, a 10.7 GB file, on an NVIDIA RTX 5060 Ti:

| | Reads | Writes |
|---|---|---|
| all of it on the card | 3,650 tokens a second | 125 tokens a second |
| `gpu_memory=7` | 3,370 | 102 |
| `gpu_memory=7`, without keeping the parts in use on the card (`expert_store="off"`) | 2,520 | 57 |

So a model like this loses little by not fitting. An ordinary model loses a lot, because all of it is needed for every word: there, choose a smaller file.

## 7. Guessing ahead

A small model can guess what a big one is about to write. Checking a guess is quicker than writing, so when it guesses well you gain. You give it with `draft=`,
and both have to come from the same family.

Whether you gain depends on what you ask for. Code is easy to guess, and a story isn't. This is Qwen3.5-4B with Qwen3.5-0.8B guessing, on an RTX 5060 Ti, in
tokens a second:

| | Alone | With the small one |
|---|---|---|
| Writing a Python function | 83 | 117 |
| Writing a story | 83 | 80 |
| Summing up a long text | 80 | 69 |

```text
speed("unsloth/Qwen3.5-4B-GGUF:Q8_0", draft="unsloth/Qwen3.5-0.8B-GGUF:Q8_0")
```

The small one has to be a quarter of the big one's size or less. It can also make things much worse: I gave Gemma 4 26B-A4B the little E2B to guess with, and it
went from 126 tokens a second to 55. That model is a mixture of experts, so it's quick for its size already. So measure it with and without, with a question of
your own in `speed`, and leave it out if you don't gain.

It's for NVIDIA cards, and needs room on the card for both. On a Mac I found it slower.

There's a simpler kind that's always on, and needs no second model: when an answer repeats something from the conversation, such as code you asked it to change,
it copies ahead. You don't need to do anything.

## 8. The same answer everywhere

```python
speed(MODEL, mode="exact")
```

Normally a model takes small shortcuts for speed, and because of them two different computers can give slightly different answers, even with `temperature=0`.
`mode="exact"` takes none. It's for tests, and for comparing models, where you need the same answer every time on any computer.

## What to expect

Roughly, from computers I have:

| | Model | Reads | Writes |
|---|---|---|---|
| An Intel i7-4790 from 2014, no graphics card | Gemma 4 E2B, 2.5 GB | 160 tokens a second | 9 tokens a second |
| A Mac mini with an M6 | the same | 3,600 | 54 |
| Google Colab's free graphics card, a Tesla T4 | the same | 730 | 80 |
| An NVIDIA RTX 5060 Ti, 16 GB | Gemma 4 26B-A4B, 10.7 GB | 3,650 | 125 |

## In short

1. Check that it's using the graphics card.
2. Turn off `thinking` where you don't need it, and ask for short answers.
3. Put long texts first and questions last.
4. Choose a model that fits on the card: see [which model?](getting-started.md#which-model)
5. If it doesn't fit, choose a mixture of experts.
