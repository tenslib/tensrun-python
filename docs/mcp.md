# Use tools that other people wrote

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tensrun-python/blob/main/docs/colab/mcp.ipynb)

[Your own functions](tools.md) are one way to let a model do things. Another is MCP, the Model Context Protocol: a common way to share tools, so that one made for
any AI program works in the others. There are MCP servers for calendars, maps, databases, web pages and much else. This page gives a few of them to a model on your
own computer.

**You'll need** 2.5 GB of space for the model, which downloads the first time, and these. The last two are the servers we'll use:

```bash
pip install "tensrun[mcp]" mcp-server-time mcp-server-fetch
```

`[mcp]` adds what `tensrun` needs to talk to MCP servers. That's quite a few packages, so they're left out unless you ask for them.

**An MCP server is a program that runs on your computer, and can do whatever you can.** Only use ones from people you trust, just as with anything else you
install.

## 1. Something that knows the time

```python
import tensrun

MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"

with tensrun.mcp("python -m mcp_server_time") as clock:
    print(tensrun.run(MODEL, "What time is it in Tokyo?", tools=clock.tools, thinking=False))
```

`mcp` starts the server with the command you give it, and asks what tools it has. At the end of the `with` block the server stops. Most servers say on their own
page which command to use. Many say `uvx` and a name, which works here too if you have [uv](https://docs.astral.sh/uv/).

The command can also be a list, `tensrun.mcp(["python", "-m", "mcp_server_time"])`. Use that when a part of it has spaces or comes from somewhere else, such as a
folder that somebody typed in.

## 2. See what it can do

The tools are ordinary Python functions, so you can look at them, and call them yourself:

```python
clock = tensrun.mcp("python -m mcp_server_time")

for tool in clock.tools:
    print(tool.__name__, "-", tool.__doc__.splitlines()[0])

print(clock["get_current_time"](timezone="Europe/London"))
```

Without `with`, a server runs until you call `clock.close()` or your program ends.

It's worth looking, because a small model does better with a few tools than with many. To give it just one, write `tools=[clock["get_current_time"]]`.

## 3. Beside your own

```python
reminders = []

def remind_me(what: str, time: str) -> str:
    """Sets a reminder, at a time such as 18:30 in London."""
    reminders.append((time, what))
    return "done"

chat = tensrun.chat(MODEL, tools=[clock["convert_time"], remind_me], thinking=False)
print(chat.say("What time is it in London when it's 18:00 in Tokyo?"))
print(chat.say("Remind me to ring Ratty at that time."))
print(reminders)
```

The model asked the server for the first answer, and your function for the second. It doesn't know or care which is which.

## 4. Fill in an object

[`extract`](text-to-spreadsheet.md) turns a text into an object of your own class. Give it tools, and it finds things out first:

```python
from dataclasses import dataclass

@dataclass
class Call:
    tokyo_time: str
    london_time: str

print(tensrun.extract(MODEL, "When it's 18:00 in Tokyo, what time is it in London?", Call, tools=[clock["convert_time"]]))
clock.close()
```

Your own functions work here as well. As always, add `| None` to anything that it may not be able to find out.

## 5. Ask before it does anything

This server reads web pages:

```python
def ask_me(call):
    print(f"[may I? {call}]")
    return call.arguments.get("url", "").startswith("https://example.com")      # or: return input("y/n? ") == "y"

with tensrun.mcp("python -m mcp_server_fetch") as web:
    chat = tensrun.chat(MODEL, tools=web.tools, allow=ask_me, thinking=False)
    print(chat.say("What does the page https://example.com say it's for?"))
```

`allow` sees every call before it's made, and returns `True` or `False`. Use it with any tool that changes things, spends money or sends something out, and remember
that **a web page or an email can have instructions hidden in it**, which the model may follow. A model that can read strangers' words and also delete your files
needs somebody in between.

## 6. Keys, and servers somewhere else

Some servers need a key. They don't see the environment variables of your program, so you hand over what each one needs, and it gets nothing else:

```text
tensrun.mcp("uvx some-server", env={"SOME_KEY": os.environ["SOME_KEY"]})
```

Others run on the web already. Give their address in place of a command:

```text
tensrun.mcp("https://example.com/mcp", headers={"Authorization": "Bearer ..."})
```

What the model asks of a server like that leaves your computer, of course.

## The whole program

A chat that knows the time, can read web pages, and asks you before it opens one:

```python
import tensrun

MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"


def allow(call):
    if call.name != "fetch":
        return True
    return input(f"Open {call.arguments['url']}? [y/n] ").strip().lower() == "y"


def main():
    with tensrun.mcp("python -m mcp_server_time") as clock, tensrun.mcp("python -m mcp_server_fetch") as web:
        chat = tensrun.chat(MODEL, tools=[*clock.tools, *web.tools], allow=allow, thinking=False, when_full="forget")
        print("Ask me something. An empty line ends it.")
        while question := input("> ").strip():
            for piece in chat.say(question, stream=True):
                print(piece, end="", flush=True)
            print()


if __name__ == "__main__":
    main()
```

## Good to know

- **If a server doesn't start,** the error has what it printed. The first time, one that `uvx` has to download can take more than the minute it's given:
  `timeout=300` gives it five.
- **Two servers with tools of the same name** can't be told apart. `prefix="work_"` puts something before the names of one.
- **It works in [`async` programs](async.md) too.** Start the server before your program gets busy, as you would a model.
- **Long answers fill the model's memory.** A web page can be very long, so `ctx=16384` or `when_full="forget"` may help.
- **If it doesn't use a tool when it should,** say where to look ("Look in my calendar."), or try another model. Small ones vary a lot in this.
