# Changelog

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
