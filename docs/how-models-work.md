# See how a model works

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/how-models-work.ipynb)

Some of what language models do looks clever, and some of it looks daft. Most of it makes sense once you've seen how they work. This page is nine small experiments
to try, and no maths. Change anything you like in them: that's the best way to find out.

**You'll need** `pip install tensrun`, and 2.6 GB of space for two models, which download the first time.

## 1. It reads pieces, not letters

```python
import tensrun

model = tensrun.load("goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S")
tokenizer = model.tokenizer

def pieces(text):
    return [tokenizer.decode([token]) for token in tokenizer.encode(text, add_special=False)]

for text in ["The Mole had been working very hard all the morning.", "Pangbourne", "strawberry", "1234 + 5678"]:
    print(pieces(text))
```

```text
['The', ' Mole', ' had', ' been', ' working', ' very', ' hard', ' all', ' the', ' morning', '.']
['P', 'ang', 'bourne']
['strawberry']
['1', '2', '3', '4', ' +', ' ', '5', '6', '7', '8']
```

These pieces are called tokens. Common words are one each, and rarer ones are put together from several. The model never sees the letters inside a piece, only
which piece it is. Keep "strawberry" in mind for later.

## 2. It writes one piece at a time

```python
print(tensrun.run(model, "Name the planets in order from the sun.", thinking=False, max_tokens=5))
print(tensrun.run(model, "Name the planets in order from the sun.", thinking=False, max_tokens=15))
```

It doesn't work out an answer and then write it down. It chooses one piece, adds it to the end, reads the whole lot again and chooses the next. So it can't go back
and change its mind, and if you stop it early, there's no ending waiting somewhere.

## 3. Each piece is a choice

Ask the same thing 40 times and count what comes back:

```python
from collections import Counter

QUESTION = "Finish this sentence with one word: Mole opened the picnic basket and took out a"

def count(times=40, **settings):
    answers = Counter()
    for seed in range(times):
        answer = tensrun.run(model, QUESTION, seed=seed, max_tokens=8, thinking=False, **settings)
        answers[answer.strip(" .*\n").lower()] += 1
    for word, number in answers.most_common():
        print(f"{word:>14} {'#' * number}")

count(temperature=1)
```

```text
         apple ######################
      sandwich ##################
```

For every piece, the model gives each one it knows a score, and then one is drawn, like a raffle where some have more tickets. `seed` decides the draw: the same
seed gives the same answer, and without one you get a new draw each time. (On another computer the scores differ by a hair, so your numbers won't be quite
these.)

## 4. Turn up the temperature

`temperature` says how much the scores matter. At 0 the best one always wins. Higher up, the others get more of a chance:

```python
print("temperature=0")
count(temperature=0)
print("temperature=2, and nothing ruled out")
count(temperature=2, top_p=1, top_k=0, min_p=0)
```

```text
temperature=0
         apple ########################################
temperature=2, and nothing ruled out
      sandwich ###############
         apple ########
           ham #
          cake #
      tomatoes #
      licorice #
        pickle #
         kazoo #
      recliner #
```

Somebody has packed a kazoo and an armchair. (I've left out a few that weren't words, and you'll get some of those too.) Normally that can't happen, because pieces with hardly any chance are
taken out of the draw first. `top_p`, `top_k` and `min_p` do that, and here they're turned off.

So use a low temperature for facts and for filling in forms, and a higher one for names, stories and ideas.

## 5. It remembers nothing

```python
print(tensrun.run(model, "My name is Mole. Say hello.", thinking=False))
print(tensrun.run(model, "What's my name?", thinking=False, max_tokens=40))
```

It has no idea. But a chat does remember:

```python
chat = tensrun.chat(model, thinking=False)
chat.say("My name is Mole. Say hello.")
print(chat.say("What's my name?"))

for message in chat.messages:
    print(message)
```

The model is no different. The chat keeps a list of everything that's been said, and gives the model all of it to read, every time. That's why long conversations
slow down and why there's a limit to them. It also means you can change its past:

```python
chat.messages[0]["content"] = "My name is Toad. Say hello."
chat.messages[1]["content"] = "Hello, Toad!"
del chat.messages[2:]
print(chat.say("What's my name?"))
```

## 6. It makes things up

There's no such book as this one:

```python
BOOK = "Who wrote the 1923 novel The Badger of Pangbourne, and what is it about? Two sentences."

print(tensrun.run(model, BOOK, thinking=False, temperature=0))
```

Mine said that it was by E. M. Forster, and set in the English countryside. The model isn't lying. It writes what's likely to come next, and after a question about a
novel, that's an author. It has no feeling of not knowing.

Telling it that it may say so helps:

```python
print(tensrun.run(model, BOOK, system="If you aren't sure that something exists, say that you don't know it.", thinking=False, temperature=0))
```

Giving it something to read helps much more:

```python
NOTE = "From the shop's list: 'The Badger of Pangbourne, by Edith Marlow, 1923. A badger opens a tea shop.'"

print(tensrun.run(model, f"{NOTE}\n\n{BOOK}", thinking=False, temperature=0))
```

That's how to get answers you can rely on, and it's what [asking your own documents](ask-your-documents.md) is about.

## 7. Thinking is writing

```python
for question in ["How many times does the letter r appear in strawberry? Just the number.", "Is 91 a prime number? Yes or no."]:
    for thinking in (False, True):
        chat = tensrun.chat(model, thinking=thinking, temperature=0, max_tokens=1500)
        answer = chat.say(question)
        print(f"{answer:<5} after {chat.reply.usage['completion_tokens']} tokens, thinking={thinking}")
print(chat.reply.reasoning[:600])
```

```text
2     after 2 tokens, thinking=False
3     after 139 tokens, thinking=True
Yes   after 2 tokens, thinking=False
No    after 241 tokens, thinking=True
```

Without thinking it got both wrong. "strawberry" is one piece, so there are no letters to count, and it has to guess. When it thinks, it writes the word out letter by
letter first, and then it can read what it wrote. 91 is 7 times 13, and it finds that by trying.

So thinking isn't something that goes on behind the writing. It is writing, in a place you don't usually look, and it takes as long as any other.

## 8. Meaning as numbers

Another kind of model turns a text into a list of numbers, so that texts about similar things get similar lists:

```python
words = ["king", "queen", "boat", "ship", "river", "toast"]
lists = tensrun.embed("BAAI/bge-small-en-v1.5", words)
print(len(lists[0]), "numbers for each, such as", [round(number, 3) for number in lists[0][:4]])

print(" " * 7 + "".join(f"{word:>7}" for word in words))
for word, one in zip(words, lists):
    print(f"{word:<7}" + "".join(f"{sum(a * b for a, b in zip(one, other)):7.2f}" for other in lists))
```

```text
          king  queen   boat   ship  river  toast
king      1.00   0.73   0.55   0.53   0.53   0.55
queen     0.73   1.00   0.57   0.59   0.53   0.54
boat      0.55   0.57   1.00   0.74   0.74   0.55
ship      0.53   0.59   0.74   1.00   0.64   0.56
river     0.53   0.53   0.74   0.64   1.00   0.53
toast     0.55   0.54   0.55   0.56   0.53   1.00
```

1 is the same, and around 0.55 is nothing in common for this model. Kings go with queens, boats with ships and rivers, and toast with nobody. It works for
sentences too, and that's how a program finds the right page when you don't use the same words as the page does:

```python
pages = ["How to bleed a radiator", "Looking after a wooden boat", "What to feed a hedgehog"]
question = "My heating has gone cold at the top"
asked, *found = tensrun.embed("BAAI/bge-small-en-v1.5", [question, *pages])
for page, numbers in zip(pages, found):
    print(f"{sum(a * b for a, b in zip(asked, numbers)):.2f}  {page}")
```

## 9. Be somebody else

Everything a model says depends on what's in front of it, so a few words at the start change all of it:

```python
for who in ["You are Mr. Toad, who boasts about everything.", "You are Badger, who is gruff and uses very few words.", "You are a railway timetable."]:
    print(f"[{who}]")
    print(tensrun.run(model, "How was your day?", system=who, thinking=False, max_tokens=80, seed=1))
    print()
```

## What to remember

- It reads and writes in pieces, one after another, and draws each one from the likely ones.
- It only knows what it was trained on and what's in front of it. So put what matters in front of it.
- Sounding sure means nothing. Check what matters.
- If it gets something wrong that takes working out, let it think, or ask it to go step by step.

From here, try [turning text into data](text-to-spreadsheet.md), [giving it some tools](tools.md), or [going further with tenslib](going-further.md), where you can
watch it think and say exactly what it may write.
