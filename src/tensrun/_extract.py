"""Answers as objects: ``extract`` reads a text, a picture, or what tools find out, into a type of the program's own."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, TypeVar, overload

from tensrun._chat import Chat, Images, seeing
from tensrun._models import Name
from tensrun._tools import Allow, Tool, _is_pydantic, _named, _object, _schema, _value

T = TypeVar("T")

# The model is shown the fields as well as held to them: one that is only held to them doesn't know what is asked, and makes things up.
ASKED = "Extract what the user's text says, as JSON that fits this schema:\n{}\nUse null for what the text does not say."

# With tools it is two messages of one chat: a question, for which the model finds things out, and the same put as JSON (a reply can't be
# held to a schema and be free to call a tool). The second sees what the tools returned, which the answer may have left out. And the
# first says what will be asked for: without that gemma-4-E2B often called nothing, or passed over what it was not asked outright.
FIND = "Use the tools to find out what is needed to fill in this JSON schema. You will be asked for the JSON afterwards.\n{}"
PUT = "Give your answer as JSON that fits this schema:\n{}\nUse null for what is not known."


@overload
def extract(
    model: Name, text: str, into: type[T], *, system: str | None = None, images: Images = ..., tools: Sequence[Tool] = (),
    allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = 0, thinking: bool | None = False, **settings: Any,
) -> T: ...


@overload
def extract(  # a Literal or a union is no type[T] to a type checker
    model: Name, text: str, into: Any, *, system: str | None = None, images: Images = ..., tools: Sequence[Tool] = (),
    allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = 0, thinking: bool | None = False, **settings: Any,
) -> Any: ...


def extract(
    model: Name, text: str, into: Any, *, system: str | None = None, images: Images = (), tools: Sequence[Tool] = (),
    allow: Allow | None = None, max_rounds: int = 20, raise_tool_errors: bool = False, download: bool = True,
    max_tokens: int | None = None, temperature: float | None = 0, thinking: bool | None = False, **settings: Any,
) -> Any:
    """Reads what a text says into an object: ``extract(model, "Alice turned 30 last week.", Person)`` returns a ``Person``.

    ``into``: a dataclass, a ``TypedDict`` or a Pydantic model, a list of them (``list[Person]``), or a plain type, such as
    ``Literal["bug", "question"]`` to sort texts. The model is shown the names of the fields, their types, the class's docstring and
    any text in ``Annotated[float, "for one"]``.

    A field that the text may not mention needs ``| None`` or a default, which it then gets. Without either the model has to
    write something there, and makes it up. What is returned fits ``into``, but may still be wrong: check what matters.

    ``system``: anything else the model should know (``"Prices are in euros."``). ``images``: pictures to read, with the text or
    in place of it (``""``), for a model that can see.

    ``tools``: functions the model may call to find things out. Then ``text`` is a question, or what to do
    (``extract(model, "When is the picnic?", Picnic, tools=[search_letters])``), and the object is filled in from what they return.
    ``allow``, ``max_rounds`` and ``raise_tool_errors`` are ``chat``'s.

    ``temperature`` is 0 and ``thinking`` off unless they are given; None is the
    model's own habit. The rest is ``chat``'s.

    An answer that is cut off, or does not fit, raises ``ValueError``."""
    if taken := sorted(settings.keys() & {"schema", "grammar", "response_format"}):
        raise TypeError(f"{', '.join(taken)}: extract makes its own, from the type")
    if not text.strip() and not images:
        raise ValueError("there is no text and no picture to extract from")
    # Before the model is opened, which takes longer than finding a mistake.
    schema = _schema(into, "extract", (), every=True)
    # The engine writes objects best, and a list or a choice is put into one.
    whole = _is_pydantic(into) or schema.get("type") == "object"
    if not whole:
        schema = _object({"value": schema}, ["value"])
    shown = json.dumps(schema, ensure_ascii=False)
    told = (FIND if tools else ASKED).format(shown)
    chat = Chat(
        model, system=f"{system}\n\n{told}" if system else told, tools=tools, allow=allow, max_rounds=max_rounds,
        raise_tool_errors=raise_tool_errors, download=download, max_tokens=max_tokens, temperature=temperature, thinking=thinking,
        **seeing(model, images, settings),
    )
    chat._shows_schema = False      # it is in the system message, or in the second one
    if tools:
        chat.say(text, images=images)
        # The tools are still offered, so that what was read needs no reading again, and none may be called.
        chat._request = {**chat._request, "tool_choice": "none"}
        written = chat.say(PUT.format(shown), schema=schema)
    else:
        written = chat.say(text, images=images, schema=schema)
    if chat.reply is not None and chat.reply.finish_reason == "length":
        raise ValueError(f"the answer was cut off before its end: a greater max_tokens or ctx allows more. It began {written[:200]!r}")
    try:
        found = json.loads(written)
        return _value(found if whole else found["value"], into, _named(into))
    except (ValueError, TypeError, KeyError) as e:  # a class of the program's may refuse a value in its own way
        raise ValueError(f"the answer does not fit {_named(into)}: {e}") from e
