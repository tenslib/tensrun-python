# Changelog

## 0.1.8

0.1.7 was not published: this is what changed since 0.1.6.

- `mcp("command")` gives a model the tools of an MCP server, as functions you can mix with your own. It needs `pip install "tensrun[mcp]"`.
  [A page about it](https://github.com/tenslib/tensrun-python/blob/main/docs/mcp.md).
- `extract` takes `tools`, as `chat` does: the model finds things out first, and then fills in your object.
- New tutorial: [see how a model works](https://github.com/tenslib/tensrun-python/blob/main/docs/how-models-work.md), with nine small experiments. It and three others can now be opened in
  Google Colab too.

## 0.1.6

- For `async` programs: `arun`, and `asay` and `asteps` of a chat. The program goes on while the model works, and a task that's cancelled stops the model.
  [A page about it](https://github.com/tenslib/tensrun-python/blob/main/docs/async.md).
- Tools can be `async` functions, and so can `allow`, in an ordinary program too.
- `devices()` lists your graphics cards and processor, with how much memory each has and how much is free, so a program can choose a model that fits.
- **Fixed:** after some emoji, the rest of a reply came only when it ended, with a few letters there twice ("it wasas for everyone").
- **Fixed:** Ctrl-C while the model is still reading a long text stops it. Before, the next question had to wait until it had read it all.
- It needs tenslib 0.2.4, where both of these are fixed.
- Type checkers accept `stream=` with a value that's only known while the program runs.

## 0.1.5

- `schema=` shows the model the schema as well as holding it to it. Some models came back with an empty answer when your question didn't mention JSON.

## 0.1.4

- `embed(model, texts, numpy=True)` gives a NumPy array with a row for each text, which makes searching a large collection much faster. It needs tenslib 0.2.2, and
  NumPy only if you ask for it.
- `models()` no longer lists importance matrices, which are kept beside some models and can't be run.

## 0.1.3

- `chat(..., when_full="forget")` or `"summary"`: a conversation can go on for as long as you like. When it fills what the model can read at once, the oldest
  questions and answers are taken out, or summed up. They're kept in `chat.forgotten`. Without it you get an error, as before.
- Five of the tutorials can be [opened in Google Colab](https://github.com/tenslib/tensrun-python/blob/main/docs/colab.md), and run in your browser.

## 0.1.2

- `extract(model, text, Person)`: what a text or a picture says as an object of your own class. It takes dataclasses, `TypedDict`s and Pydantic models, lists of
  them, and plain types such as `Literal`.
- Tools can take a `datetime.date`. An argument the model gives as null, where the function has a default that isn't None, is now left to the default.
- A model file that has been written again since it was opened is opened again, and no longer answered by the old one.
- A few words of a name find the current version of a model when an older one is still in the Hugging Face cache. They were refused as fitting two models.
- [Tutorials](https://github.com/tenslib/tensrun-python/blob/main/docs/README.md), from a first answer to a program that answers from your own documents. Each ends with a
  whole program to copy.

## 0.1.1

- Tools: `run` and `chat` take `tools=[...]`, ordinary Python functions the model may call to find its answer. Their names, docstrings and type hints are all
  it needs. `allow=` is asked before each call, `max_rounds=` limits how many times over the model may ask (`TooManyRounds`), and `raise_tool_errors=True` raises a
  tool's exception instead of telling the model.
- `Chat.steps()`: an answer as it happens, with each `ToolCall` and its `ToolResult`.
- It needs tenslib 0.2.1, which reads the calls of Gemma models better.

## 0.1.0

The first release: `run`, `chat`, `serve`, `embed`, `rerank`, `models` and `pull`, named after the commands of the program tensrun, and `load`, which gives the
`tenslib.Model` behind a name. A model given by its Hugging Face name is downloaded the first time, and so is what it needs to see pictures
where its repository has that.
