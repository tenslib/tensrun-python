"""Asking a model: ``run`` for one question, ``chat`` for a conversation, and the tools it may use to answer."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import AsyncIterator, Coroutine, Generator, Iterator, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any, Literal, overload

import tenslib

from tensrun._async import Asked, AsyncWaiter, Stopped, Turns, Waiter
from tensrun._models import OPTIONS, Name, open_model, unknown
from tensrun._tools import Allow, Tool, ToolCall, ToolResult, Tools, TooManyRounds, remembered

WhenFull = Literal["error", "forget", "summary"]
"""What a chat does when the conversation no longer fits the model's context (``chat`` says what each is)."""

Images = str | os.PathLike[str] | bytes | Sequence[str | os.PathLike[str] | bytes]

# What a reply can be asked for besides the settings the functions name: the fields of a chat request that tenslib's engine reads and
# that make sense where the answer is text. The engine passes over a field it does not know, so a misspelt one is caught here.
SETTINGS = frozenset(
    "max_tokens temperature thinking schema seed stop top_p top_k min_p typical_p repeat_penalty repeat_last_n presence_penalty "
    "frequency_penalty mirostat mirostat_tau mirostat_eta grammar response_format reasoning_effort chat_template_kwargs".split()
)


def _split(settings: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A call's settings as the model's options and the request's fields; those that are None are not given."""
    given = {k: v for k, v in settings.items() if v is not None}
    if "temp" in given:
        if "temperature" in given:
            raise TypeError("temp and temperature are the same setting: give one of them")
        given["temperature"] = given.pop("temp")
    if of_the_chat := sorted(given.keys() & {"tools", "allow", "max_rounds", "raise_tool_errors", "when_full"}):
        raise TypeError(f"{', '.join(of_the_chat)}: given to chat(), for the whole conversation")
    if not (OPTIONS | SETTINGS).issuperset(given):
        raise unknown(set(given) - OPTIONS - SETTINGS, OPTIONS | SETTINGS, "a setting of a model or of a reply")
    options = {k: v for k, v in given.items() if k in OPTIONS}
    request = {k: v for k, v in given.items() if k not in OPTIONS}
    thinking = request.pop("thinking", None)
    if thinking is not None:
        request["chat_template_kwargs"] = {**request.get("chat_template_kwargs", {}), "enable_thinking": bool(thinking)}
    schema = request.pop("schema", None)
    if schema is not None:
        # A JSON schema, or a Pydantic model, which can say its own.
        request["json_schema"] = schema.model_json_schema() if hasattr(schema, "model_json_schema") else schema
    return options, request


def _said(text: str, images: Images) -> str | list[dict[str, Any]]:
    """A user message's content: the text, or OpenAI's parts with the pictures before it."""
    if isinstance(images, (str, bytes, os.PathLike)):
        images = [images]
    parts: list[dict[str, Any]] = []
    for image in images:
        data = image if isinstance(image, bytes) else Path(image).read_bytes()
        kind = "png" if data.startswith(b"\x89PNG") else "jpeg"
        url = f"data:image/{kind};base64,{base64.b64encode(data).decode()}"
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return [*parts, {"type": "text", "text": text}] if parts else text


# A model that is held to a schema it has not seen doesn't know what is asked: it may write blank space until it is cut off. "On one line"
# is for gemma-4-E2B, which did that between two fields, later in a chat.
_FITS = "Answer as JSON, on one line, that fits this schema:"


def _shown(messages: list[dict[str, Any]], schema: Any) -> list[dict[str, Any]]:
    """The messages with the schema after the last of them, the question. (Not in a system message: some templates take none, and a
    conversation would be read again from its beginning.)"""
    *before, last = messages
    asked = f"{_FITS}\n{json.dumps(schema, ensure_ascii=False)}"
    content = last["content"]
    if isinstance(content, str):
        content = f"{content}\n\n{asked}"
    else:
        content = [*content, {"type": "text", "text": asked}]
    return [*before, {**last, "content": content}]


# A summary in place of what was forgotten is a question and its answer, since every model's template takes those (a second system
# message, or any, not all do), and the conversation can be saved and carried on with it. The first words tell it from the person's own.
_SUMMARY = "This is a summary of what we said earlier:"
_SUM_UP = (
    "Above is the earlier part of a conversation between a user and an assistant. Write a short summary of it, in two parts.\n"
    "1. Everything the user said about themselves and what they want, each in a few words: their name, other people, likes, what they "
    "can't have or do, dates, amounts, decisions. Begin with \"The user is called\" if they gave their name.\n"
    "2. One sentence on what was talked about.\n"
    "Write only the summary."
)


def _is_summary(message: dict[str, Any]) -> bool:
    return message["role"] == "user" and isinstance(message["content"], str) and message["content"].startswith(_SUMMARY)


def _words(message: dict[str, Any]) -> str:
    """A message's text: what it says, and the calls it makes."""
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = "\n".join(part["text"] if part["type"] == "text" else "(a picture)" for part in content)
    calls = message.get("tool_calls")
    return f"{content}\n{json.dumps(calls)}".strip() if calls else content


def seeing(model: Name, images: Images, settings: dict[str, Any]) -> dict[str, Any]:
    """The settings of a chat whose first message has these pictures: with its projector from the start, so that it is not opened twice."""
    if images and not isinstance(model, tenslib.Model) and not settings.keys() & {"projector", "mmproj"}:
        return {**settings, "projector": True}
    return settings


class Chat:
    """A conversation with a model, which remembers what was said (``chat`` makes one).

    ``model`` is the ``tenslib.Model`` it talks to, ``messages`` the conversation so far as OpenAI's messages (a list that may
    be changed), with the calls of tools and their results, ``forgotten`` the messages that ``when_full`` took out of it, and ``reply``
    the last reply whole: a ``tenslib.Reply``, with what a reasoning model thought and the token counts."""

    # Whether a message with a schema shows it to the model; ``extract`` says it in its own words.
    _shows_schema = True

    def __init__(
        self, model: Name, *, system: str | None = None, tools: Sequence[Tool] = (), allow: Allow | None = None, max_rounds: int = 20,
        raise_tool_errors: bool = False, download: bool = True, when_full: WhenFull = "error", **settings: Any,
    ) -> None:
        if max_rounds < 1:
            raise ValueError(f"max_rounds {max_rounds}: at least 1")
        if when_full not in ("error", "forget", "summary"):
            raise ValueError(f'when_full {when_full!r}: "error", "forget" or "summary"')
        self._when_full = when_full
        self._turns = Turns()
        # Before the model is opened, which takes longer than finding a mistake.
        self._tools = Tools(tools, allow, raise_tool_errors)
        self._max_rounds = max_rounds
        self._options, self._request = _split(settings)
        self._name = model
        self._download = download
        self.model = open_model("chat", model, download, self._options)
        # Whether its projector is open with it, or that is not this class's to say (a model the program opened).
        self._sees = isinstance(model, tenslib.Model) or bool(self._options.get("projector") or self._options.get("mmproj"))
        self.system = system
        self.messages: list[dict[str, Any]] = []
        self.forgotten: list[dict[str, Any]] = []
        # By how many tokens the last request was more than `_size` made it: the template's own words, and pictures.
        self._unseen = 0
        self.reply: tenslib.Reply | None = None
        self.reset()

    def reset(self) -> None:
        """Starts the conversation again, from its system message if it has one."""
        self.messages = [{"role": "system", "content": self.system}] if self.system else []
        self.forgotten = []
        self._unseen = 0
        self.reply = None

    @overload
    def say(
        self, text: str, *, images: Images = ..., stream: Literal[False] = False, max_tokens: int | None = None,
        temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> str: ...

    @overload
    def say(
        self, text: str, *, images: Images = ..., stream: Literal[True], max_tokens: int | None = None,
        temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> Iterator[str]: ...

    @overload
    def say(        # a program that decides while it runs
        self, text: str, *, images: Images = ..., stream: bool, max_tokens: int | None = None,
        temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> str | Iterator[str]: ...

    def say(
        self, text: str, *, images: Images = (), stream: bool = False, max_tokens: int | None = None,
        temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> str | Iterator[str]:
        """Says ``text`` to the model, with ``images`` if any (PNG or JPEG files, or their bytes), and returns its answer; with
        ``stream=True``, the answer's text piece by piece as it is written. ``settings`` (``temperature``, ``max_tokens``, ...)
        are this message's alone; those given to ``chat`` hold for every message. They are the same ones.

        With tools, it calls what the model asks for and goes on until the model has answered; the text is all it wrote on the way.
        ``steps`` shows the calls as well.

        When the conversation no longer fits the model's context, this raises ``RequestError``, unless ``chat`` was told ``when_full``:
        ``reset()``, or take old messages out of ``messages``. A message that fails is not remembered, unless tools were called for it: what they did is done, so
        ``messages`` has it."""
        pieces = _text(self._begin(text, images, {
            **settings, "max_tokens": max_tokens, "temperature": temperature, "thinking": thinking, "schema": schema,
        }, Waiter()))
        return pieces if stream else "".join(pieces)

    def steps(
        self, text: str, *, images: Images = (), max_tokens: int | None = None, temperature: float | None = None,
        thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> Iterator[str | ToolCall | ToolResult]:
        """``say``, step by step as it happens: pieces of the answer's text (``str``), each ``ToolCall`` before it is made, and its
        ``ToolResult`` after. Leaving the loop at a call means that it is not made. Later versions may have other kinds of steps:
        pass over those you don't know."""
        return self._begin(text, images, {
            **settings, "max_tokens": max_tokens, "temperature": temperature, "thinking": thinking, "schema": schema,
        }, Waiter())

    @overload
    def asay(
        self, text: str, *, images: Images = ..., stream: Literal[False] = False, max_tokens: int | None = None,
        temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> Coroutine[Any, Any, str]: ...

    @overload
    def asay(
        self, text: str, *, images: Images = ..., stream: Literal[True], max_tokens: int | None = None,
        temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> AsyncIterator[str]: ...

    def asay(
        self, text: str, *, images: Images = (), stream: bool = False, max_tokens: int | None = None,
        temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> Coroutine[Any, Any, str] | AsyncIterator[str]:
        """``say`` for an ``async`` program, which goes on with other things while the model works: ``await chat.asay("...")``, or
        ``async for piece in chat.asay("...", stream=True)``.

        ``async`` tools run on the program's own event loop, and plain ones on a thread beside it. If the task is cancelled (by
        ``asyncio.timeout``, say), the model stops, and the message isn't remembered unless tools were called for it. A plain tool can't
        be stopped, and is waited for. Messages to the same chat take turns."""
        waiter = AsyncWaiter()
        pieces = Asked(_text(self._begin(text, images, {
            **settings, "max_tokens": max_tokens, "temperature": temperature, "thinking": thinking, "schema": schema,
        }, waiter)), waiter, self._turns)
        return pieces if stream else _whole(pieces)

    def asteps(
        self, text: str, *, images: Images = (), max_tokens: int | None = None, temperature: float | None = None,
        thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> AsyncIterator[str | ToolCall | ToolResult]:
        """``steps`` for an ``async`` program: ``async for step in chat.asteps("...")``. See ``asay``."""
        waiter = AsyncWaiter()
        return Asked(self._begin(text, images, {
            **settings, "max_tokens": max_tokens, "temperature": temperature, "thinking": thinking, "schema": schema,
        }, waiter), waiter, self._turns)

    def _begin(
        self, text: str, images: Images, settings: dict[str, Any], waiter: Waiter
    ) -> Generator[str | ToolCall | ToolResult, None, None]:
        """A message's steps, its settings and pictures looked at now and not when the first step is asked for."""
        options, request = _split(settings)
        if options:
            raise TypeError(f"{', '.join(sorted(options))}: options of the model, given to chat() when it is opened")
        content = _said(text, images)
        # Opening takes a while: an async program has it done on the message's thread, with the first step.
        later = isinstance(waiter, AsyncWaiter)
        if not isinstance(content, str) and not later:
            self._open_eyes()
        return self._answer(content, {**self._request, **request}, waiter)

    def _open_eyes(self) -> None:
        """Opens the model again with its projector, for the first picture. This chat lets go of it first, so that it is not in
        memory twice; where the model has no projector it is as before, and the error says so."""
        if self._sees:
            return
        del self.model
        try:
            self.model = open_model("chat", self._name, self._download, self._options, see=True)
        except BaseException:
            self.model = open_model("chat", self._name, self._download, self._options)
            raise
        self._sees = True

    def _answer(
        self, content: str | list[dict[str, Any]], request: dict[str, Any], waiter: Waiter
    ) -> Generator[str | ToolCall | ToolResult, None, None]:
        if not isinstance(content, str):
            self._open_eyes()
        kept = list(self.messages)
        gone: list[dict[str, Any]] = []
        new: list[dict[str, Any]] = [{"role": "user", "content": content}]

        def remember() -> None:
            self.messages = [*kept, *new]
            self.forgotten += gone

        try:
            yield from self._rounds(kept, new, gone, request, waiter)
        except GeneratorExit:
            # Left before its end: what was written is what was said.
            remember()
            raise
        except BaseException:
            if any(m["role"] == "tool" for m in new):
                remember()
            raise
        remember()

    def _size(self, messages: list[dict[str, Any]]) -> int:
        """About how many tokens these messages take: their text's, and a few for what the template puts around each."""
        tokenizer = self.model.tokenizer
        return sum(len(tokenizer.encode(_words(m), add_special=False)) + 8 for m in messages)

    def _make_room(
        self, kept: list[dict[str, Any]], new: list[dict[str, Any]], gone: list[dict[str, Any]], request: dict[str, Any], full: bool,
        waiter: Waiter,
    ) -> bool:
        """Takes the oldest questions, each with all that answered it, from ``kept`` to ``gone`` if there is no room for the next reply,
        or if the model has said that it is ``full``. Returns whether it did.

        It goes on until the conversation fills half the context and not only until the reply fits: what is left has to be read again
        from the beginning, and this way that is once in many questions, not at each."""
        context = self.model.info["context"]
        reply = min(request.get("max_tokens") or context // 4, context // 2)
        size = self._size([*kept, *new]) + self._unseen
        if not full and size + reply <= context:
            return False
        summary = context // 8 if self._when_full == "summary" else 0
        start = next((i for i, m in enumerate(kept) if m["role"] != "system"), len(kept))
        # Where the new message is too long by itself, nothing is gained by forgetting: the model says so.
        if self._size([*kept[:start], *new]) >= context:
            return False
        end = start
        while end < len(kept) and (end == start or size + summary > context // 2 or size + summary + reply > context):
            after = next((i for i in range(end + 1, len(kept)) if kept[i]["role"] == "user"), len(kept))
            size -= self._size(kept[end:after])
            end = after
        if end == start:
            return False
        old = kept[start:end]
        # (A summary is a question and its answer, the oldest there are.)
        said = old[2:] if _is_summary(old[0]) else old
        kept[start:end] = self._sum_up(old, summary, waiter) if summary and said else []
        gone += said
        return True

    def _sum_up(self, old: list[dict[str, Any]], length: int, waiter: Waiter) -> list[dict[str, Any]]:
        """The messages that stand for ``old`` from now on: a summary of at most ``length`` tokens, by the model itself."""
        tokenizer = self.model.tokenizer
        tokens = tokenizer.encode("\n\n".join(f"{m['role']}: {_words(m)}" for m in old), add_special=False)
        # In parts that fit: a conversation that was saved with a longer context may be longer than this one.
        # With each go the summary so far, the instruction, the summary to come, and the template's words.
        room = self.model.info["context"] - 2 * length - len(tokenizer.encode(_SUM_UP, add_special=False)) - 32
        if room < 64:      # a context of a few hundred tokens: forgotten, as without a summary
            return []
        summary = ""
        for at in range(0, len(tokens), room):
            text = f"{summary}\n\n{tokenizer.decode(tokens[at:at + room])}\n\n---\n\n{_SUM_UP}".strip()
            with self.model.chat(text, stream=True, max_tokens=length, temperature=0, chat_template_kwargs={"enable_thinking": False}) as stream:
                waiter.watch(stream)
                written = "".join(piece.text for piece in stream if piece.kind == "answer")
            waiter.check()
            summary = written.strip() or summary
        if not summary:
            return []
        return [{"role": "user", "content": f"{_SUMMARY}\n{summary}"}, {"role": "assistant", "content": "Thank you. Let's go on from there."}]

    def _rounds(
        self, kept: list[dict[str, Any]], new: list[dict[str, Any]], gone: list[dict[str, Any]], request: dict[str, Any], waiter: Waiter
    ) -> Generator[str | ToolCall | ToolResult, None, None]:
        """The model's replies, and the calls between them, until one is an answer. Each is added to ``new``, which is a conversation
        that can go on wherever this stops: every call in it has a result. What is forgotten on the way goes from ``kept`` to ``gone``."""
        offered = self._tools.request()
        schema = request.get("json_schema") if self._shows_schema else None
        rounds = 0
        while True:
            waiter.check()
            written: list[str] = []
            makes_room = self._when_full != "error"
            if makes_room:
                self._make_room(kept, new, gone, request, False, waiter)
            sent = [*kept, *new]
            if schema is not None and new[-1]["role"] == "user":
                sent = _shown(sent, schema)
            try:
                with self.model.chat(sent, stream=True, **request, **offered) as stream:
                    waiter.watch(stream)
                    try:
                        for piece in stream:
                            if piece.kind == "answer":
                                written.append(piece.text)
                                yield piece.text
                    except GeneratorExit:
                        new.append({"role": "assistant", "content": "".join(written)})
                        raise
                    waiter.check()
                    reply = self.reply = stream.reply
            except tenslib.RequestError as e:
                # It was longer than it looked.
                if makes_room and not written and e.type == "exceed_context_size_error" and self._make_room(kept, new, gone, request, True, waiter):
                    continue
                raise
            if makes_room and reply is not None and reply.usage:
                self._unseen = max(0, reply.usage["prompt_tokens"] - self._size([*kept, *new]))
            # The stream is closed by now: a tool may ask the same model something, which takes one request at a time.
            assert reply is not None
            # Calls in a reply that max_tokens cut off are not whole.
            calls = reply.tool_calls if offered and reply.finish_reason != "length" else []
            if not calls:
                if rounds and offered and not "".join(written).strip() and reply.finish_reason != "length":
                    # Some models say nothing after a tool's result while tools are offered, and answer when none are. Once.
                    offered = {}
                    continue
                new.append({"role": "assistant", "content": "".join(written)})
                return
            if rounds == self._max_rounds:
                raise TooManyRounds(
                    f"the model asked for tools {rounds} times over and has not answered: max_rounds allows more, and messages has what was done"
                )
            rounds += 1
            asked: dict[str, Any] = {"role": "assistant", "content": "".join(written) or None, "tool_calls": [remembered(c) for c in calls]}
            if reply.reasoning:
                # What a reasoning model thought before a call, which its template keeps until it has answered.
                asked["reasoning_content"] = reply.reasoning
            results = [{"role": "tool", "tool_call_id": c["id"], "content": "Error: the program stopped before this call"} for c in calls]
            new += [asked, *results]
            for raw, told in zip(calls, results):
                call, wrong = self._tools.read(raw)
                yield call
                waiter.check()
                result, error = self._tools.run(call, wrong, waiter)
                told["content"] = result.text
                if error is not None:
                    raise error
                yield result

    def __repr__(self) -> str:
        return f"Chat({self.model.id!r}, {len(self.messages)} messages)"


def _text(steps: Generator[str | ToolCall | ToolResult, None, None]) -> Generator[str, None, None]:
    """The text among a message's steps, with an empty line where calls stood between two parts of it."""
    wrote = called = False
    with closing(steps):
        for step in steps:
            if not isinstance(step, str):
                called = True
                continue
            if wrote and called:
                yield "\n\n"
            wrote, called = True, False
            try:
                yield step
            except Stopped as e:        # given up, and not merely left
                steps.throw(e)


async def _whole(pieces: AsyncIterator[str]) -> str:
    return "".join([piece async for piece in pieces])


def chat(
    model: Name, *, system: str | None = None, tools: Sequence[Tool] = (), allow: Allow | None = None, max_rounds: int = 20,
    raise_tool_errors: bool = False, download: bool = True, when_full: WhenFull = "error", max_tokens: int | None = None,
    temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> Chat:
    """Starts a conversation with a model: ``chat.say("...")`` returns its answers, and it remembers what was said.

    ``model`` and ``download`` are ``load``'s. ``system``: how it should behave (``"You are a pirate."``).

    ``tools``: functions the model may call to find its answer, with type hints for what they take. Their names, docstrings and hints
    are what the model knows of them. What it gives is checked against the hints, but not whether it is wise:

    - ``allow``: a function that is given each ``ToolCall`` before it is made, and returns whether it may be. Without it, all are made.
    - ``max_rounds``: how many times over it may ask for tools before it answers; then ``TooManyRounds`` is raised.
    - ``raise_tool_errors``: an exception in a tool is told to the model, which can try something else; with this, it is raised.

    ``when_full``: what to do when the conversation no longer fits what the model can read at once (``ctx``). What is taken out of
    ``messages`` is then in ``forgotten``, and the system message always stays.

    - ``"error"``: ``RequestError``, and the program decides;
    - ``"forget"``: the oldest questions and their answers are taken out, until about half is free;
    - ``"summary"``: the same, and the model sums them up first, which takes a moment. The summary stays in the conversation. It may
      leave something out.

    For every reply:

    - ``max_tokens``: its greatest length in tokens (about three quarters of a word each);
    - ``temperature``: how freely it writes; 0 gives the likeliest answer, the same each time;
    - ``thinking``: whether a reasoning model reasons first (its own habit where not said);
    - ``schema``: a JSON schema, or a Pydantic model's class, that the answer must fit: it is then JSON text. The model is shown
      it after your text, which ``messages`` keeps as you gave it.

    ``settings``: any option of the model (``device``, ``ctx``, ...: see ``load``), and any other setting of a reply by OpenAI's name
    (``seed``, ``stop``, ``top_p``, ...). One that is neither is an error."""
    return Chat(
        model, system=system, tools=tools, allow=allow, max_rounds=max_rounds, raise_tool_errors=raise_tool_errors, download=download,
        when_full=when_full, max_tokens=max_tokens, temperature=temperature, thinking=thinking, schema=schema, **settings,
    )


@overload
def run(
    model: Name, prompt: str, *, system: str | None = None, images: Images = ..., stream: Literal[False] = False,
    tools: Sequence[Tool] = (), allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> str: ...


@overload
def run(
    model: Name, prompt: str, *, system: str | None = None, images: Images = ..., stream: Literal[True],
    tools: Sequence[Tool] = (), allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> Iterator[str]: ...


@overload
def run(
    model: Name, prompt: str, *, system: str | None = None, images: Images = ..., stream: bool,
    tools: Sequence[Tool] = (), allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> str | Iterator[str]: ...


def run(
    model: Name, prompt: str, *, system: str | None = None, images: Images = (), stream: bool = False,
    tools: Sequence[Tool] = (), allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> str | Iterator[str]:
    """Asks a model one thing and returns its answer as text; with ``stream=True``, piece by piece as it is written.

    ``images``: pictures to show it with the prompt (PNG or JPEG files, or their bytes), for a model that can see. The rest is
    ``chat``'s, ``tools`` among them."""
    asked = Chat(
        model, system=system, tools=tools, allow=allow, max_rounds=max_rounds, raise_tool_errors=raise_tool_errors, download=download,
        max_tokens=max_tokens, temperature=temperature, thinking=thinking, schema=schema, **seeing(model, images, settings),
    )
    return asked.say(prompt, images=images, stream=stream)


@overload
def arun(
    model: Name, prompt: str, *, system: str | None = None, images: Images = ..., stream: Literal[False] = False,
    tools: Sequence[Tool] = (), allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> Coroutine[Any, Any, str]: ...


@overload
def arun(
    model: Name, prompt: str, *, system: str | None = None, images: Images = ..., stream: Literal[True],
    tools: Sequence[Tool] = (), allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> AsyncIterator[str]: ...


def arun(
    model: Name, prompt: str, *, system: str | None = None, images: Images = (), stream: bool = False,
    tools: Sequence[Tool] = (), allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> Coroutine[Any, Any, str] | AsyncIterator[str]:
    """``run`` for an ``async`` program, which goes on with other things while the model works: ``await tensrun.arun(model, "...")``, or
    ``async for piece in tensrun.arun(model, "...", stream=True)``. ``Chat.asay`` says what becomes of tools, and of a task that is
    cancelled. Opening the model is done beside the program too, downloading it included, which goes on if the task is cancelled."""
    waiter = AsyncWaiter()

    def asked() -> Generator[str | ToolCall | ToolResult, None, None]:
        waiter.opening = True
        chat = Chat(
            model, system=system, tools=tools, allow=allow, max_rounds=max_rounds, raise_tool_errors=raise_tool_errors, download=download,
            max_tokens=max_tokens, temperature=temperature, thinking=thinking, schema=schema, **seeing(model, images, settings),
        )
        waiter.opening = False
        waiter.check()
        yield from chat._begin(prompt, images, {}, waiter)

    pieces = Asked(_text(asked()), waiter)
    return pieces if stream else _whole(pieces)
