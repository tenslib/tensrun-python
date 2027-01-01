# Build a chat assistant

By the end of this page you'll have a chat program for your terminal. It remembers what you say, writes its answers as you watch, and can pick up tomorrow where
you left off today.

**You'll need** `pip install tensrun`, and 2.5 GB of space for the model, which downloads the first time.

## 1. A conversation

`run` forgets everything as soon as it has answered. `chat` remembers:

```python
import tensrun

MODEL = "goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S"

chat = tensrun.chat(MODEL, system="You are a friendly cookery teacher. Keep answers short.", thinking=False)
print(chat.say("I have eggs, spinach and some old bread. What can I make?"))
print(chat.say("I don't like spinach. What now?"))
```

The second question only makes sense because it remembers the first.

## 2. What it remembers

A model has no memory of its own. Each time, it's given the whole conversation to read, and `chat.messages` is that conversation:

```python
for message in chat.messages:
    print(f"{message['role']:>9}: {message['content'][:70]!r}")
```

It's an ordinary list, so you can look at it, change it, or take things out. What isn't in it, the model doesn't know. That includes today's date, so if that
matters, say so at the start:

```python
from datetime import date

chat = tensrun.chat(MODEL, system=f"You are a helpful assistant. Today is {date.today():%A %d %B %Y}.", thinking=False)
print(chat.say("What day is it tomorrow?"))
```

`tensrun` keeps the model open and remembers what it has already read, so a new chat starts at once, and a long conversation isn't read again from the beginning
for every question.

## 3. Write it as it comes

```python
for piece in chat.say("Tell me something surprising about octopuses.", stream=True):
    print(piece, end="", flush=True)
print()
```

If you press Ctrl-C in the middle, the model stops. That question and its half answer are forgotten, and everything before them is kept.

## 4. See what it's thinking

Some models can reason before they answer. Turn it on for one question, and look at `chat.reply` afterwards:

```python
print(chat.say("A bat and a ball cost 1.10 together. The bat costs 1.00 more than the ball. What does the ball cost?", thinking=True))
print("\nIt thought:", chat.reply.reasoning[:400], "...")
print("\nTokens:", chat.reply.usage["completion_tokens"])
```

`chat.reply` has the last answer with everything about it: the reasoning, how many tokens it took, and how fast it was. The reasoning isn't kept in `messages`,
so it doesn't fill up the conversation.

## 5. Save it for tomorrow

The messages are plain lists and dictionaries, so they can be saved as JSON:

```python
import json
from pathlib import Path

saved = Path("chat.json")
saved.write_text(json.dumps(chat.messages, indent=1), encoding="utf-8")

later = tensrun.chat(MODEL, thinking=False)
later.messages = json.loads(saved.read_text(encoding="utf-8"))
print(later.say("What were we talking about?"))
```

Nothing is saved unless you do it yourself.

## 6. When the conversation gets too long

A model can only read so much at once, which is called its context. When a conversation outgrows it, you get an error, because only you know what can be
forgotten. `when_full` says what to do instead:

```python
SYSTEM = "You are a friendly travel agent. Answer in about fifty words."

small = tensrun.chat(MODEL, system=SYSTEM, when_full="forget", ctx=700, thinking=False)      # very little room, to see it happen
for question in [
    "Hello! I'm Alice, and I'd like a holiday in May with my brother Arthur.", "We both love trains, and I can't eat nuts.",
    "Let's go to Whitby. What can we see there?", "What should we pack?", "Is there a good walk along the cliffs?",
    "Tell me about the abbey.", "What could we do if it rains?", "Are there boat trips?", "What would be a nice present to bring home?",
]:
    small.say(question)
    print(f"{len(small.messages):>3} messages remembered, {len(small.forgotten)} forgotten: {question}")
print(small.say("What's my name, and what can't I eat?"))
```

It takes out the oldest questions with their answers, and never the `system` message. It makes plenty of room each time, because the model has to read the
conversation again from the start afterwards, and you don't want that at every question.

By the end it has no idea who Alice is. If that matters, use `when_full="summary"`, and the model sums up the oldest part before it goes. Here's the same
conversation, carried on from all that was said:

```python
summed = tensrun.chat(MODEL, system=SYSTEM, when_full="summary", ctx=700, thinking=False)
summed.messages += small.forgotten + small.messages[1:]
print(summed.say("What's my name, and what can't I eat?"))
print(summed.messages[1]["content"])
```

That takes a moment, and a small model can leave something out. I tried it on twelve conversations, and in one of them it forgot that Mr. Toad was allergic to
cats. So put anything that must never be lost in `system`.

Whatever is taken out is in `chat.forgotten`, if you want to save it. To give the model more room instead, use `ctx=16384` or more. That takes more memory, and
[making it faster](faster.md) says how much.

## The whole program

It saves after every answer. Type `/new` to start again, and `/quit` to stop.

```python
import json
import sys
from datetime import date
from pathlib import Path

import tensrun

MODEL = sys.argv[1] if len(sys.argv) > 1 else "goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S"
SAVED = Path("chat.json")


def main():
    chat = tensrun.chat(MODEL, system=f"You are a helpful assistant. Today is {date.today():%A %d %B %Y}.", when_full="summary", thinking=False)
    if SAVED.exists():
        # The system message is today's, not the one that was saved.
        chat.messages += [m for m in json.loads(SAVED.read_text(encoding="utf-8")) if m["role"] != "system"]
        print(f"(carrying on, with {len(chat.messages) - 1} messages)")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text == "/new":
            chat.reset()
            SAVED.unlink(missing_ok=True)
            continue
        if not text:
            continue
        try:
            for piece in chat.say(text, stream=True):
                print(piece, end="", flush=True)
            print()
        except KeyboardInterrupt:
            print("\n(stopped, and forgotten)")
        SAVED.write_text(json.dumps(chat.messages, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
```

## Ideas for more

- Give it [your own functions to use](tools.md), so that it can look things up and do things.
- Let it [answer from your own documents](ask-your-documents.md).
- For a window instead of a terminal, `tensrun.serve(MODEL).wait()` gives you a chat page in your browser: see [using it from other programs](serve.md).
