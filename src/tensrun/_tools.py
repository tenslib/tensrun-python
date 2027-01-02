"""Tools: Python functions a model may call. What a function takes is read from its type hints, as a JSON schema for the model, and what
the model gives is checked against them and turned into them before the call."""

from __future__ import annotations

import collections.abc
import dataclasses
import datetime
import enum
import inspect
import json
import os
import re
import types
import typing
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from tensrun._async import Waiter, settled

Tool = Callable[..., Any]


class TooManyRounds(RuntimeError):
    """The model went on asking for tools and did not answer (``max_rounds``)."""


@dataclass(frozen=True)
class ToolCall:
    """A call the model asks for: ``name`` of the tool, and its ``arguments`` by name, as the function is to get them. (Where they
    do not fit the function they are as the model wrote them, and the call is not made.) ``id`` is the call's own in ``messages``."""

    name: str
    arguments: dict[str, Any]
    id: str = ""

    def __str__(self) -> str:
        return f"{self.name}({', '.join(f'{k}={v!r}' for k, v in self.arguments.items())})"


@dataclass(frozen=True)
class ToolResult:
    """What came of a ``call``: ``value`` is what the function returned and ``text`` what the model is told. ``error`` is None, or why
    there is no value: the function's own exception, a ``PermissionError`` where ``allow`` said no, or a ``TypeError`` or
    ``ValueError`` where the model asked for a tool that is not there or with arguments that do not fit."""

    call: ToolCall
    value: Any
    text: str
    error: Exception | None = None


Allow = Callable[[ToolCall], "bool | Awaitable[bool]"]


class Tools:
    """The tools of a chat, and the rules for calling them."""

    def __init__(self, tools: Sequence[Tool], allow: Allow | None, raise_errors: bool) -> None:
        if callable(tools) or isinstance(tools, (str, bytes, collections.abc.Mapping)):
            raise TypeError("tools: a list of functions, such as tools=[get_weather]")
        self._functions: dict[str, _Function | Ready] = {}
        for tool in tools:
            function = getattr(tool, "_ready", None) or _Function(tool)
            if function.name in self._functions:
                raise ValueError(f"tools: two are named {function.name}, and a model can't tell them apart{' (mcp has prefix= for this)' if isinstance(function, Ready) else ''}")
            self._functions[function.name] = function
        self._allow = allow
        self._raise = raise_errors

    def request(self) -> dict[str, Any]:
        """The fields of a chat request that offer them."""
        if not self._functions:
            return {}
        return {"tools": [f.described for f in self._functions.values()], "parallel_tool_calls": True}

    def read(self, asked: dict[str, Any]) -> tuple[ToolCall, Exception | None]:
        """A call as the reply has it, and what is wrong with it, if anything."""
        name, written = asked["function"]["name"], asked["function"]["arguments"]
        arguments: Any = {}
        try:
            arguments = _object_in(written)
            if arguments is None:
                raise ValueError("the arguments are not a whole JSON object")
            if name not in self._functions:
                raise ValueError(f"there is no tool {name}. There are: {', '.join(self._functions)}")
            return ToolCall(name, self._functions[name].read(arguments), asked.get("id", "")), None
        except Exception as e:  # a dataclass or a Pydantic model of the program's may refuse a value in its own way
            return ToolCall(name, arguments if isinstance(arguments, dict) else {}, asked.get("id", "")), e

    def run(self, call: ToolCall, wrong: Exception | None, waiter: Waiter) -> tuple[ToolResult, Exception | None]:
        """Makes a call, if it may be made. An exception of the function's is in the result, and beside it where the program wants it
        raised, so that the conversation has it first."""
        if wrong is None and self._allow is not None:
            allowed = settled(self._allow(call), waiter)
            # Not merely true: much is that was not meant as a yes.
            if not isinstance(allowed, bool):
                raise TypeError(f"allow must return True or False, and it returned {allowed!r}")
            if not allowed:
                wrong = PermissionError("this call was not allowed, and nothing was done")
        if wrong is not None:
            return ToolResult(call, None, _told(wrong), wrong), None
        try:
            value = settled(self._functions[call.name].call(**call.arguments), waiter)
            text = value if isinstance(value, str) else json.dumps(value, default=_plain, ensure_ascii=False)
        except Exception as e:
            return ToolResult(call, None, _told(e), e), e if self._raise else None
        return ToolResult(call, value, text), None


def _told(error: Exception) -> str:
    return f"Error: {type(error).__name__}: {error}"


def _object_in(written: str) -> dict[str, Any] | None:
    try:
        found = json.loads(written or "{}")
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def remembered(asked: dict[str, Any]) -> dict[str, Any]:
    """A call as the conversation keeps it. Arguments that are no JSON are left out: a chat template can't take them, and the
    conversation could not go on."""
    function = asked["function"]
    return asked if _object_in(function["arguments"]) is not None else {**asked, "function": {**function, "arguments": "{}"}}


class _Function:
    """A tool: its name, how it is described to the model, and what its arguments are turned into."""

    def __init__(self, call: Tool) -> None:
        if isinstance(call, collections.abc.Mapping):
            raise TypeError("tools: functions, not their descriptions. tensrun.load(model).chat(messages, tools=...) takes those")
        self.name: str = getattr(call, "__name__", "")
        if not callable(call) or isinstance(call, type) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", self.name):
            raise TypeError(f"tools: {call!r} is not a function with a name of its own (letters, digits and _, at most 64)")
        if inspect.isasyncgenfunction(call):
            raise TypeError(f"{self.name}: an async function that yields can't be a tool: return the whole of it")
        self.call = call
        hints = _hints(call, self.name)
        try:
            parameters = inspect.signature(call).parameters
        except ValueError as e:
            raise TypeError(f"{self.name}: what it takes can't be read: {e}") from e
        self._hints: dict[str, Any] = {}
        self._required: list[str] = []
        properties: dict[str, Any] = {}
        for name, parameter in parameters.items():
            where = f"{self.name}: the parameter {name}"
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                raise TypeError(f"{where} has no name a model could give it by (*, ** or /)")
            if name not in hints:
                raise TypeError(f"{where} has no type hint, such as {name}: str")
            hint = hints[name]
            if parameter.default is None and not _takes_none(hint):
                hint = typing.Optional[hint]
            optional = parameter.default is not parameter.empty
            properties[name] = _schema(_without_none(hint) if optional else hint, where, ())
            if parameter.default is parameter.empty:
                self._required.append(name)
            else:
                try:
                    properties[name] = {**properties[name], "default": json.loads(json.dumps(parameter.default, default=_plain))}
                except (TypeError, ValueError):
                    pass  # the function's own affair: the model may leave it out
            self._hints[name] = hint
        function: dict[str, Any] = {"name": self.name}
        if says := inspect.getdoc(call):
            function["description"] = says
        function["parameters"] = _object(properties, self._required)
        self.described = {"type": "function", "function": function}

    def read(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return _fields(arguments, self._hints, self._required, self.name)


class Ready:
    """A tool that comes with its own description, as an MCP server's does: what ``_Function`` reads from a function is given here.

    ``call`` is ``async``, and ``schema`` the JSON schema of what it takes, by which the arguments are checked."""

    def __init__(self, name: str, about: str, schema: dict[str, Any], call: Callable[..., Awaitable[Any]]) -> None:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name):
            raise ValueError(f"tools: {name!r} can't be a tool's name (letters, digits and _, at most 64): mcp's prefix= can change how it begins")
        self.name = name
        self.call = call
        self._given = schema
        self._shown = {"type": "object", "properties": {}, **_plainer(schema)}
        function: dict[str, Any] = {"name": name, "parameters": self._shown}
        if about:
            function["description"] = inspect.cleandoc(about)
        self.described = {"type": "function", "function": function}

    def read(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """The arguments, if they fit. A null for what may be left out is a way of leaving it out."""
        from jsonschema.exceptions import best_match  # type: ignore[import-untyped]  # a dependency of mcp's
        from jsonschema.validators import validator_for  # type: ignore[import-untyped]

        given = {k: v for k, v in arguments.items() if v is not None or k in self._given.get("required", ())}
        if extra := [n for n in given if n not in self._shown["properties"]] if self._shown.get("additionalProperties") is False else []:
            raise TypeError(f"{self.name}: there is no {', '.join(extra)}. There are: {', '.join(self._shown['properties']) or 'none'}")
        wrong = best_match(validator_for(self._given)(self._given).iter_errors(given))
        if wrong is not None:
            raise ValueError(f"{'.'.join(map(str, (self.name, *wrong.absolute_path)))}: {wrong.message}")
        return given


def _plainer(schema: dict[str, Any]) -> dict[str, Any]:
    """Somebody else's JSON schema, as a model is best shown it: what it refers to in its place, no titles, and no null for what may be
    left out (``_schema`` says why). What it allows is the same or less."""
    try:
        schema = _without_refs(schema, {**schema.get("definitions", {}), **schema.get("$defs", {})}, "", ())
    except TypeError:
        pass        # one that holds itself: as it is

    def plain(part: Any, optional: bool = False) -> Any:
        if not isinstance(part, dict):
            return part
        part = {k: v for k, v in part.items() if k not in ("$schema", "$id", "definitions") and not (k == "title" and isinstance(v, str))}
        choices = part.get("anyOf")
        if optional and isinstance(choices, list):
            rest = [c for c in choices if c != {"type": "null"}]
            if len(rest) == 1 and isinstance(rest[0], dict):
                part = {**rest[0], **{k: v for k, v in part.items() if k != "anyOf"}}
                part.pop("title", None)
        if optional and part.get("default", 0) is None:
            del part["default"]
        if isinstance(fields := part.get("properties"), dict):
            part["properties"] = {n: plain(f, n not in part.get("required", ())) for n, f in fields.items()}
            part.setdefault("additionalProperties", False)
        for key in ("items", "additionalProperties"):
            if key in part:
                part[key] = plain(part[key])
        for key in ("anyOf", "oneOf", "allOf"):
            if isinstance(part.get(key), list):
                part[key] = [plain(c) for c in part[key]]
        return part

    made: dict[str, Any] = plain(schema)
    return made


def _object(properties: dict[str, Any], required: Sequence[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


_PLAIN = {str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null", Path: "string"}
_LISTS = (list, set, frozenset, collections.abc.Sequence, collections.abc.Iterable, collections.abc.Collection)
_DICTS = (dict, collections.abc.Mapping)


def _hints(of: Any, where: str) -> dict[str, Any]:
    try:
        return typing.get_type_hints(of, include_extras=True)
    except (NameError, TypeError) as e:
        raise TypeError(f"{where}: the type hints of {of.__name__} can't be read: {e}") from e


def _parts(hint: Any) -> tuple[Any, tuple[Any, ...]]:
    """A hint's kind and what is in its brackets, with ``X | Y`` and ``Optional`` as ``Union``."""
    origin = typing.get_origin(hint)
    return (typing.Union if origin is types.UnionType else origin or hint), typing.get_args(hint)


def _takes_none(hint: Any) -> bool:
    kind, args = _parts(hint)
    if kind in (typing.Annotated, typing.Required, typing.NotRequired):
        return _takes_none(args[0])
    return hint in (None, type(None), Any) or (kind is typing.Union and any(_takes_none(a) for a in args))


def _without_none(hint: Any) -> Any:
    """The hint of what may be left out, without its None: leaving it out says that, and a plain type is what every model's template
    can show."""
    kind, args = _parts(hint)
    if kind is typing.Annotated:
        return Annotated[(_without_none(args[0]), *args[1:])]
    rest = [a for a in args if a not in (None, type(None))] if kind is typing.Union else []
    return typing.Union[tuple(rest)] if rest else hint


def _with_none(hint: Any) -> Any:
    """The hint with None as one of its choices, and what is said about it still about the whole."""
    kind, args = _parts(hint)
    if kind in (typing.Required, typing.NotRequired):
        return _with_none(args[0])
    if kind is typing.Annotated:
        return Annotated[(_with_none(args[0]), *args[1:])]
    return hint if _takes_none(hint) else typing.Optional[hint]


def _is_pydantic(hint: Any) -> bool:
    return isinstance(hint, type) and hasattr(hint, "model_json_schema") and hasattr(hint, "model_validate")


def _members(hint: Any, where: str) -> tuple[dict[str, Any], list[str]] | None:
    """The fields of a dataclass or a ``TypedDict`` and those that must be given; None for any other hint."""
    if dataclasses.is_dataclass(hint) and isinstance(hint, type):
        hints = _hints(hint, where)
        given = [f for f in dataclasses.fields(hint) if f.init]
        needed = [f.name for f in given if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
        return {f.name: hints[f.name] for f in given}, needed
    if typing.is_typeddict(hint):
        return _hints(hint, where), sorted(hint.__required_keys__)
    return None


def _schema(hint: Any, where: str, inside: tuple[Any, ...], every: bool = False) -> dict[str, Any]:
    """The JSON schema of a type hint. ``inside``: the classes it is a part of, as one that holds itself has no end. ``every``: a field
    that may be left out is asked for all the same, with null for leaving it out. A model that fills in a form does better so: it
    writes 0 for an age it was not told where it is only offered a number.

    The chat templates that show it to the models read little of JSON schema: Gemma's passes over ``anyOf``, and over ``enum`` without
    a ``type``. So each has a type wherever there is one to give."""
    kind, args = _parts(hint)
    if kind is typing.Annotated:
        schema = _schema(args[0], where, inside, every)
        # Text beside the type, or what has one, as Pydantic's Field(description=...).
        says = [t for t in (a if isinstance(a, str) else getattr(a, "description", None) for a in args[1:]) if isinstance(t, str)]
        if args[0] is datetime.date and says:
            says.append(f"({schema['description']})")
        return {**schema, "description": " ".join(says)} if says else schema
    if kind in (typing.Required, typing.NotRequired):
        return _schema(args[0], where, inside, every)
    if hint is Any:
        return {}
    if hint is None:
        return {"type": "null"}
    if isinstance(hint, type) and hint in _PLAIN:
        return {"type": _PLAIN[hint]}
    if hint is datetime.date:
        return {"type": "string", "format": "date", "description": "YYYY-MM-DD"}
    if kind is typing.Literal:
        return _choices(args, hint, where)
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        return _choices([m.value for m in hint], hint, where)
    if kind is typing.Union:
        options = [_schema(a, where, inside, every) for a in args]
        kinds = [o["type"] for o in options if o.keys() == {"type"}]
        return {"type": kinds} if len(kinds) == len(options) and len(set(kinds)) == len(kinds) else {"anyOf": options}
    if kind in _LISTS or (kind is tuple and (not args or (len(args) == 2 and args[1] is ...))):
        return {"type": "array", **({"items": _schema(args[0], where, inside, every)} if args else {})}
    if kind in _DICTS and (not args or args[0] is str):
        return {"type": "object", **({"additionalProperties": _schema(args[1], where, inside, every)} if args else {})}
    if hint in inside:
        raise TypeError(f"{where}: {hint.__name__} holds itself, which can't be described to a model")
    if _is_pydantic(hint):
        whole = hint.model_json_schema()
        return _without_refs(whole, whole.get("$defs", {}), where, ())
    if (members := _members(hint, where)) is not None:
        fields, needed = members
        asked = {n: h if n in needed else _with_none(h) if every else _without_none(h) for n, h in fields.items()}
        schema = _object({n: _schema(h, f"{where}.{n}", (*inside, hint), every) for n, h in asked.items()}, list(asked) if every else needed)
        # A dataclass without a docstring has its signature for one, which says nothing more.
        about = hint.__doc__ or ""
        return {**schema, "description": inspect.cleandoc(about)} if about and not about.startswith(f"{hint.__name__}(") else schema
    raise TypeError(f"{where}: {_named(hint)} can't be described to a model. str, int, float, bool, date, list, dict, Literal and dataclasses can")


def _choices(values: Sequence[Any], hint: Any, where: str) -> dict[str, Any]:
    if not values or not all(type(v.value if isinstance(v, enum.Enum) else v) in _PLAIN for v in values):
        raise TypeError(f"{where}: {_named(hint)} has values that JSON doesn't")
    plain = [v.value if isinstance(v, enum.Enum) else v for v in values]
    kinds = list(dict.fromkeys(_PLAIN[type(v)] for v in plain if type(v) in _PLAIN))
    return {"type": kinds[0] if len(kinds) == 1 else kinds, "enum": plain}


def _without_refs(schema: Any, defs: dict[str, Any], where: str, inside: tuple[str, ...]) -> Any:
    """A Pydantic model's schema with what it refers to put in its place: its references are to the top of a document of its own."""
    if isinstance(schema, list):
        return [_without_refs(s, defs, where, inside) for s in schema]
    if not isinstance(schema, dict):
        return schema
    if isinstance(ref := schema.get("$ref"), str):
        name = ref.rpartition("/")[2]
        if name in inside or name not in defs:
            raise TypeError(f"{where}: {name} holds itself, which can't be described to a model")
        rest = {k: v for k, v in schema.items() if k != "$ref"}
        return {**_without_refs(defs[name], defs, where, (*inside, name)), **rest}
    return {k: _without_refs(v, defs, where, inside) for k, v in schema.items() if k != "$defs"}


def _named(hint: Any) -> str:
    return hint.__name__ if isinstance(hint, type) and not typing.get_args(hint) else str(hint)


def _fields(given: Any, hints: dict[str, Any], required: Sequence[str], where: str) -> dict[str, Any]:
    if not isinstance(given, dict):
        raise TypeError(f"{where}: expected an object, not {json.dumps(given)}")
    if missing := [n for n in required if n not in given]:
        raise TypeError(f"{where}: missing {', '.join(missing)}")
    if extra := [n for n in given if n not in hints]:
        raise TypeError(f"{where}: there is no {', '.join(extra)}. There are: {', '.join(hints) or 'none'}")
    # A null for what may be left out, and is never None, is a way of leaving it out.
    said = {n: v for n, v in given.items() if v is not None or n in required or _takes_none(hints[n])}
    return {n: _value(v, hints[n], f"{where}.{n}") for n, v in said.items()}


def _value(given: Any, hint: Any, where: str) -> Any:
    """What the model gave, from JSON, as what the hint says; a ``TypeError`` or ``ValueError`` where it is not that."""
    kind, args = _parts(hint)
    if kind in (typing.Annotated, typing.Required, typing.NotRequired):
        return _value(given, args[0], where)
    if hint is Any:
        return given
    if kind is typing.Union:
        # A value that is one of them as it stands, before one that would have to be made into it (1 for int | float, say).
        for exact in (True, False):
            for option in args:
                if exact and not (option in (str, int, float, bool, type(None)) and type(given) is option):
                    continue
                try:
                    return _value(given, option, where)
                except (TypeError, ValueError):
                    pass
    elif hint is None or hint is type(None):
        if given is None:
            return None
    elif hint is float or hint is int:
        if isinstance(given, (int, float)) and not isinstance(given, bool) and (hint is float or given == int(given)):
            return hint(given)
    elif hint is str or hint is bool:
        if isinstance(given, hint):
            return given
    elif hint is Path:
        if isinstance(given, str):
            return Path(given)
    elif hint is datetime.date:
        if isinstance(given, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", given):
            return datetime.date.fromisoformat(given)
    elif kind is typing.Literal:
        for choice in args:
            plain = choice.value if isinstance(choice, enum.Enum) else choice
            if plain == given and isinstance(plain, bool) == isinstance(given, bool):
                return choice
    elif isinstance(hint, type) and issubclass(hint, enum.Enum):
        return hint(given)
    elif kind in _LISTS or kind is tuple:
        if isinstance(given, list):
            made = [_value(v, args[0], f"{where}[{i}]") for i, v in enumerate(given)] if args else given
            return kind(made) if kind in (set, frozenset, tuple) else made
    elif kind in _DICTS:
        if isinstance(given, dict):
            return {k: _value(v, args[1], f"{where}.{k}") for k, v in given.items()} if args else given
    elif _is_pydantic(hint):
        return hint.model_validate(given)
    elif (members := _members(hint, where)) is not None:
        fields = _fields(given, *members, where)
        return fields if typing.is_typeddict(hint) else hint(**fields)
    raise TypeError(f"{where}: {json.dumps(given, ensure_ascii=False)} is not {_wanted(hint)}")


def _wanted(hint: Any) -> str:
    kind, args = _parts(hint)
    if kind is typing.Literal:
        return "one of " + ", ".join(json.dumps(a, default=_plain, ensure_ascii=False) for a in args)
    if hint is datetime.date:
        return "a date as YYYY-MM-DD"
    if isinstance(hint, type) and hint in _PLAIN:
        return f"a JSON {_PLAIN[hint]}"
    return _named(hint)


def _plain(value: Any) -> Any:
    """What ``json`` doesn't know, as what it does."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, (set, frozenset, collections.abc.Mapping, collections.abc.KeysView, collections.abc.ValuesView)):
        return dict(value) if isinstance(value, collections.abc.Mapping) else list(value)
    if hasattr(value, "isoformat"):  # dates and times
        return value.isoformat()
    if hasattr(value, "tolist"):  # NumPy's arrays and numbers
        return value.tolist()
    raise TypeError(f"a {type(value).__name__} can't be written as JSON for the model")
