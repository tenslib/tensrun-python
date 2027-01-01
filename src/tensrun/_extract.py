"""Answers as objects: ``extract`` reads a text, or a picture, into a type of the program's own."""

from __future__ import annotations

import json
from typing import Any, TypeVar, overload

from tensrun._chat import Chat, Images, seeing
from tensrun._models import Name
from tensrun._tools import _is_pydantic, _named, _object, _schema, _value

T = TypeVar("T")

# The model is shown the fields as well as held to them: one that is only held to them doesn't know what is asked, and makes things up.
ASKED = "Extract what the user's text says, as JSON that fits this schema:\n{}\nUse null for what the text does not say."


@overload
def extract(
    model: Name, text: str, into: type[T], *, system: str | None = None, images: Images = ..., download: bool = True,
    max_tokens: int | None = None, temperature: float | None = 0, thinking: bool | None = False, **settings: Any,
) -> T: ...


@overload
def extract(  # a Literal or a union is no type[T] to a type checker
    model: Name, text: str, into: Any, *, system: str | None = None, images: Images = ..., download: bool = True,
    max_tokens: int | None = None, temperature: float | None = 0, thinking: bool | None = False, **settings: Any,
) -> Any: ...


def extract(
    model: Name, text: str, into: Any, *, system: str | None = None, images: Images = (), download: bool = True,
    max_tokens: int | None = None, temperature: float | None = 0, thinking: bool | None = False, **settings: Any,
) -> Any:
    """Reads what a text says into an object: ``extract(model, "Alice turned 30 last week.", Person)`` returns a ``Person``.

    ``into``: a dataclass, a ``TypedDict`` or a Pydantic model, a list of them (``list[Person]``), or a plain type, such as
    ``Literal["bug", "question"]`` to sort texts. The model is shown the names of the fields, their types, the class's docstring and
    any text in ``Annotated[float, "for one"]``.

    A field that the text may not mention needs ``| None`` or a default, which it then gets. Without either the model has to
    write something there, and makes it up. What is returned fits ``into``, but may still be wrong: check what matters.

    ``system``: anything else the model should know (``"Prices are in euros."``). ``images``: pictures to read, with the text or
    in place of it (``""``), for a model that can see. ``temperature`` is 0 and ``thinking`` off unless they are given; None is the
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
    asked = ASKED.format(json.dumps(schema, ensure_ascii=False))
    chat = Chat(
        model, system=f"{system}\n\n{asked}" if system else asked, download=download, max_tokens=max_tokens, temperature=temperature,
        thinking=thinking, **seeing(model, images, settings),
    )
    chat._shows_schema = False      # it is in the system message
    written = chat.say(text, images=images, schema=schema)
    if chat.reply is not None and chat.reply.finish_reason == "length":
        raise ValueError(f"the answer was cut off before its end: a greater max_tokens or ctx allows more. It began {written[:200]!r}")
    try:
        found = json.loads(written)
        return _value(found if whole else found["value"], into, _named(into))
    except (ValueError, TypeError, KeyError) as e:  # a class of the program's may refuse a value in its own way
        raise ValueError(f"the answer does not fit {_named(into)}: {e}") from e
