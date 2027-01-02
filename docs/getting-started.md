# Getting started

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/getting-started.ipynb)

This page takes you from nothing to a model answering questions on your own computer, and helps you choose one that suits it.

**You'll need** Python 3.11 or later and 2.5 GB of space for the first model. A graphics card helps, but you don't need one.

## 1. Install it

```bash
python -m venv ai
source ai/bin/activate      # on Windows: ai\Scripts\activate
pip install tensrun
```

The first two lines make a place of its own for it, so that it can't disturb anything else you use Python for.

## 2. Ask something

```python
import tensrun

MODEL = "goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S"

print(tensrun.run(MODEL, "Why is the sky blue? Answer in two sentences."))
```

The first time, it downloads the model (which can take a little while) and says how big it is. After that it's on your computer, and you can use it without the
internet.

The name has three parts: who published it (`goldnode`), which model it is (`gemma-4-E2B-it-gnde-GGUF`), and which file of it (`Q4_K_S`). Most models come in
several files that trade size for quality. [Hugging Face](https://huggingface.co/models?library=gguf) has thousands you can use this way: look for ones with
GGUF in the name.

## 3. Watch it write

Longer answers take a while, so print them as they're written:

```python
for piece in tensrun.run(MODEL, "Write a limerick about a cat who learns to cook.", stream=True):
    print(piece, end="", flush=True)
print()
```

## 4. Change how it answers

Settings go in the same call:

```python
print(tensrun.run(
    MODEL, "Suggest a name for a bakery.",
    system="You are cheerful, and fond of puns.",     # how to behave
    temperature=0.9,                                  # higher is more varied, 0 is the same every time
    max_tokens=60,                                    # stop after this many, about 45 words
    thinking=False,                                   # don't reason first
))
```

- **`system`** is the most useful one. Say who it should be, who it's talking to, and what you don't want.
- **`temperature=0`** is for facts and for programs. The usual setting is for writing and ideas.
- **`thinking`** is for models that can reason before they answer. It helps with puzzles and sums, and it's slower. If an answer with a small `max_tokens` comes
  back empty, the model spent them all on thinking.

If you misspell a setting you get an error that suggests the right one.

## 5. See what you have

```python
for model in tensrun.models():
    print(f"{model.size / 1e9:6.1f} GB  {model.name}")
```

That lists the models from LM Studio, Ollama and other programs too, and you can use most of them without downloading them again. A few words of a name will do,
as long as they only fit one:

```python
print(tensrun.run("gemma-4 e2b q4_k_s", "Say good morning in French.", thinking=False))
```

Words only ever find models you already have. Only a full name such as `goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S` can download one. To fetch a model now and use
it later:

```python
path = tensrun.pull("goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S")
print(path.name, "is ready")
```

## Which model?

Bigger models know more and make fewer mistakes, and need more memory. What counts is the memory on your graphics card. These are all versions of Google's Gemma
4, and each fits on the card with about 1 GB left for your screen:

| Your graphics card | Try | Download |
|---|---|---|
| none | `goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S` | 2.5 GB |
| 4 GB | `goldnode/gemma-4-E4B-it-gnde-GGUF:IQ3_XXS` | 3.3 GB |
| 6 GB | `goldnode/gemma-4-E4B-it-gnde-GGUF:Q4_K_M` | 5.3 GB |
| 8 GB | `goldnode/gemma-4-12B-it-gnde-GGUF:Q3_K_M` | 6.0 GB |
| 10 GB | `goldnode/gemma-4-12B-it-gnde-GGUF:Q4_K_M` | 7.4 GB |
| 12 GB | `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ3_XXS` | 10.7 GB |
| 16 GB | `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ4_XS` | 13.4 GB |
| 24 GB | `goldnode/gemma-4-26B-A4B-it-gnde-GGUF:Q4_K_M` | 16.6 GB |

On an Apple silicon Mac the memory is shared with everything else, so go by about half of what the Mac has.

If you're not sure what your computer has, ask it:

```python
for device in tensrun.devices():
    print(device)
```

On mine that says:

```text
cuda:0: NVIDIA GeForce RTX 5060 Ti, 16.7 GB (16.5 GB free)
cpu: Intel(R) Core(TM) i7-10700K CPU @ 3.80GHz, 67.2 GB (48.7 GB free)
```

The first one is what a model uses unless you say otherwise. That card is sold as 16 GB: cards are counted in slightly bigger gigabytes than downloads are.

A program can use this to choose for itself, so that it works on other people's computers too:

```python
MODELS = {       # the best first, with its download in GB
    "goldnode/gemma-4-26B-A4B-it-gnde-GGUF:IQ4_XS": 13.4,
    "goldnode/gemma-4-12B-it-gnde-GGUF:Q4_K_M": 7.4,
    "goldnode/gemma-4-E4B-it-gnde-GGUF:Q4_K_M": 5.3,
    "goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S": 2.5,
}

best = tensrun.devices()[0]
if best.id == "cpu":
    room = 3                            # no graphics card: a small one, or it's slow
elif best.id == "metal":
    room = best.memory / 1e9 / 2        # a Mac shares its memory with everything else
else:
    room = best.memory / 1e9 * 0.85     # leaves some for the conversation and your screen

choice = next((name for name, size in MODELS.items() if size < room), list(MODELS)[-1])
print(f"{best.name}: {choice}")
```

If you want a model to use tools or follow instructions closely, `goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S` is the same size as the first one and better
at it. Most of these pages use it.

Always try the small one first. For sorting, pulling out facts and answering from a text you give it, it may be all you need, and it's several times faster.

## Is it using my graphics card?

```python
print(tensrun.load(MODEL).info["device"])
```

You'll see `cuda` for an NVIDIA card, `metal` for a Mac, or `cpu`. If you have an NVIDIA card and it says `cpu`, update its driver. The normal one is enough,
and you don't need the CUDA toolkit. Cards from AMD and Intel aren't used yet.

## When something goes wrong

| You see | What to do |
|---|---|
| `ModelNotFound: ...` | The words fit no model on your computer, or more than one. The error lists those it found. Use the full name to download one. |
| The download stops | Run it again. It carries on from where it was. |
| It's very slow | Try a smaller model, or see [making it faster](faster.md). |
| The answer stops in the middle | It reached `max_tokens`, or the model's memory for the conversation is full (`ctx=16384` gives it more). |
| The answer is wrong | Small models get facts wrong, and sound just as sure. Give them the facts to work from: see [asking about your own documents](ask-your-documents.md). |

## Where next?

- [Build a chat assistant](chat-assistant.md) that remembers what you said
- [Ask questions about your own documents](ask-your-documents.md)
- [All the tutorials](README.md)
