"""Asking a model: ``run`` for one question, ``chat`` for a conversation."""

from __future__ import annotations

import base64
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, overload

import tenslib

from tensrun._models import OPTIONS, Name, open_model, unknown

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
    if "tools" in given:
        raise TypeError("tools: a call of a tool is no text to return. tensrun.load(model).chat(messages, tools=...) gives the whole reply")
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


class Chat:
    """A conversation with a model, which remembers what was said (``chat`` makes one).

    ``model`` is the ``tenslib.Model`` it talks to, ``messages`` the conversation so far as OpenAI's messages (a list that may
    be changed), and ``reply`` the last reply whole: a ``tenslib.Reply``, with what a reasoning model thought and the
    token counts."""

    def __init__(self, model: Name, *, system: str | None = None, download: bool = True, **settings: Any) -> None:
        self._options, self._request = _split(settings)
        self._name = model
        self._download = download
        self.model = open_model("chat", model, download, self._options)
        # Whether its projector is open with it, or that is not this class's to say (a model the program opened).
        self._sees = isinstance(model, tenslib.Model) or bool(self._options.get("projector") or self._options.get("mmproj"))
        self.system = system
        self.messages: list[dict[str, Any]] = []
        self.reply: tenslib.Reply | None = None
        self.reset()

    def reset(self) -> None:
        """Starts the conversation again, from its system message if it has one."""
        self.messages = [{"role": "system", "content": self.system}] if self.system else []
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

    def say(
        self, text: str, *, images: Images = (), stream: bool = False, max_tokens: int | None = None,
        temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
    ) -> str | Iterator[str]:
        """Says ``text`` to the model, with ``images`` if any (PNG or JPEG files, or their bytes), and returns its answer; with
        ``stream=True``, the answer's text piece by piece as it is written. ``settings`` (``temperature``, ``max_tokens``, ...)
        are this message's alone; those given to ``chat`` hold for every message. They are the same ones.

        When the conversation no longer fits the model's context, this raises ``RequestError`` and remembers nothing of the message:
        ``reset()``, or take old messages out of ``messages``."""
        options, request = _split(
            {**settings, "max_tokens": max_tokens, "temperature": temperature, "thinking": thinking, "schema": schema}
        )
        if options:
            raise TypeError(f"{', '.join(sorted(options))}: options of the model, given to chat() when it is opened")
        content = _said(text, images)
        if not isinstance(content, str) and not self._sees:
            self._open_eyes()
        pieces = self._answer(content, {**self._request, **request})
        return pieces if stream else "".join(pieces)

    def _open_eyes(self) -> None:
        """Opens the model again with its projector, for the first picture. This chat lets go of it first, so that it is not in
        memory twice; where the model has no projector it is as before, and the error says so."""
        del self.model
        try:
            self.model = open_model("chat", self._name, self._download, self._options, see=True)
        except BaseException:
            self.model = open_model("chat", self._name, self._download, self._options)
            raise
        self._sees = True

    def _answer(self, content: str | list[dict[str, Any]], request: dict[str, Any]) -> Iterator[str]:
        messages = [*self.messages, {"role": "user", "content": content}]
        written: list[str] = []
        with self.model.chat(messages, stream=True, **request) as stream:
            try:
                for piece in stream:
                    if piece.kind == "answer":
                        written.append(piece.text)
                        yield piece.text
            except GeneratorExit:
                # Left before its end: what was written is what was said.
                self.messages = [*messages, {"role": "assistant", "content": "".join(written)}]
                raise
            self.reply = stream.reply
        self.messages = [*messages, {"role": "assistant", "content": "".join(written)}]

    def __repr__(self) -> str:
        return f"Chat({self.model.id!r}, {len(self.messages)} messages)"


def chat(
    model: Name, *, system: str | None = None, download: bool = True, max_tokens: int | None = None,
    temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> Chat:
    """Starts a conversation with a model: ``chat.say("...")`` returns its answers, and it remembers what was said.

    ``model`` and ``download`` are ``load``'s. ``system``: how it should behave (``"You are a pirate."``). For every reply:

    - ``max_tokens``: its greatest length in tokens (about three quarters of a word each);
    - ``temperature``: how freely it writes; 0 gives the likeliest answer, the same each time;
    - ``thinking``: whether a reasoning model reasons first (its own habit where not said);
    - ``schema``: a JSON schema, or a Pydantic model's class, that the answer must fit: it is then JSON text.

    ``settings``: any option of the model (``device``, ``ctx``, ...: see ``load``), and any other setting of a reply by OpenAI's name
    (``seed``, ``stop``, ``top_p``, ...). One that is neither is an error."""
    return Chat(
        model, system=system, download=download, max_tokens=max_tokens, temperature=temperature, thinking=thinking, schema=schema, **settings
    )


@overload
def run(
    model: Name, prompt: str, *, system: str | None = None, images: Images = ..., stream: Literal[False] = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> str: ...


@overload
def run(
    model: Name, prompt: str, *, system: str | None = None, images: Images = ..., stream: Literal[True], download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> Iterator[str]: ...


def run(
    model: Name, prompt: str, *, system: str | None = None, images: Images = (), stream: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = None, thinking: bool | None = None, schema: Any = None, **settings: Any,
) -> str | Iterator[str]:
    """Asks a model one thing and returns its answer as text; with ``stream=True``, piece by piece as it is written.

    ``images``: pictures to show it with the prompt (PNG or JPEG files, or their bytes), for a model that can see. The rest is
    ``chat``'s."""
    if images and not isinstance(model, tenslib.Model) and not settings.keys() & {"projector", "mmproj"}:
        # Opened with its projector from the start, not opened twice.
        settings["projector"] = True
    asked = Chat(
        model, system=system, download=download, max_tokens=max_tokens, temperature=temperature, thinking=thinking, schema=schema, **settings
    )
    return asked.say(prompt, images=images, stream=stream)
