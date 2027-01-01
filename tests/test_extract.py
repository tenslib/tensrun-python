import dataclasses
import json
from datetime import date
from typing import Annotated, Literal, NotRequired, TypedDict

import pydantic
import pytest
import tenslib

import tensrun
from tensrun._tools import Tools

CPU = {"device": "cpu"}


@dataclasses.dataclass
class Item:
    name: str
    price: Annotated[float, "for one"] = 1.5


@dataclasses.dataclass
class Order:
    """What someone bought."""

    placed: Annotated[date, "when it was made"]
    items: list[Item]
    kind: Literal["shop", "web"] = "web"
    note: str | None = None


class Row(TypedDict):
    name: str
    age: NotRequired[int]


class Stay(pydantic.BaseModel):
    nights: int = pydantic.Field(gt=0)
    arrival: date | None = None


@pytest.fixture
def answers(monkeypatch):
    """A model that answers with what is put in ``says``, as JSON unless it is text. What it was asked is in ``asked``."""

    class Script:
        says, finish, asked = None, "stop", None

    script = Script()

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def __iter__(self):
            text = script.says if isinstance(script.says, str) else json.dumps(script.says)
            yield tenslib.Piece("answer", text)
            self.reply = tenslib.Reply(text, finish_reason=script.finish)

    def chat(self, messages, *, stream, **request):
        script.asked = (messages, request)
        return Stream()

    monkeypatch.setattr(tenslib.Model, "chat", chat)
    return script


def test_an_object(tiny, answers):
    answers.says = {"placed": "2026-11-03", "items": [{"name": "lamp", "price": 24}, {"name": "pen", "price": None}], "kind": None, "note": None}
    order = tensrun.extract(tiny, "Two things, please.", Order, **CPU)
    assert order == Order(date(2026, 11, 3), [Item("lamp", 24.0), Item("pen", 1.5)], "web", None)

    (system, user), request = answers.asked
    schema = request["json_schema"]
    assert user == {"role": "user", "content": "Two things, please."}
    # It is shown what it is held to.
    assert system["role"] == "system" and json.dumps(schema) in system["content"]
    assert request["temperature"] == 0 and request["chat_template_kwargs"] == {"enable_thinking": False}
    # Every field is asked for, with null where the program can do without.
    p = schema["properties"]
    assert schema["description"] == "What someone bought." and schema["required"] == ["placed", "items", "kind", "note"]
    assert p["placed"] == {"type": "string", "format": "date", "description": "when it was made (YYYY-MM-DD)"}
    assert p["note"] == {"type": ["string", "null"]}
    assert {"type": "null"} in p["kind"]["anyOf"]
    item = p["items"]["items"]
    assert item["required"] == ["name", "price"] and item["properties"]["price"] == {"type": ["number", "null"], "description": "for one"}


@pytest.mark.parametrize(
    "into, says, made",
    [
        (list[Item], {"value": [{"name": "a", "price": 2}]}, [Item("a", 2.0)]),
        (list[Item], {"value": []}, []),
        (Literal["bug", "refund"], {"value": "bug"}, "bug"),
        (int | None, {"value": None}, None),
        (Item | None, {"value": {"name": "a", "price": None}}, Item("a")),
        (dict[str, int], {"a": 1}, {"a": 1}),
        (Row, {"name": "a", "age": None}, {"name": "a"}),
        (Stay, {"nights": 3, "arrival": "2027-03-09"}, Stay(nights=3, arrival=date(2027, 3, 9))),
    ],
)
def test_other_types(tiny, answers, into, says, made):
    answers.says = says
    assert tensrun.extract(tiny, "A text.", into, **CPU) == made
    assert answers.asked[1]["json_schema"]["type"] == "object"


def test_what_does_not_fit(tiny, answers):
    for into, says in [
        (Item, {"price": 1}), (Item, {"name": 1, "price": 1}), (Item, "no JSON"), (list[Item], {}), (list[Item], []), (Stay, {"nights": 0}),
        (date, {"value": "3 November 2026"}), (date, {"value": "2026-02-30"}),
    ]:
        answers.says = says
        with pytest.raises(ValueError, match="the answer does not fit"):
            tensrun.extract(tiny, "A text.", into, **CPU)
    answers.says, answers.finish = '{"name": "a", "pri', "length"
    with pytest.raises(ValueError, match="cut off.*max_tokens"):
        tensrun.extract(tiny, "A text.", Item, max_tokens=5, **CPU)


def test_what_it_is_told(tiny, answers):
    answers.says = {"name": "a", "price": 1}
    tensrun.extract(tiny, "A text.", Item, system="Prices are in euros.", temperature=0.5, thinking=None, seed=3, **CPU)
    (system, _), request = answers.asked
    assert system["content"].startswith("Prices are in euros.\n\nExtract")
    assert request["temperature"] == 0.5 and request["seed"] == 3 and "chat_template_kwargs" not in request


def test_mistakes_are_found_before_the_model_is_opened():
    with pytest.raises(TypeError, match="can't be described"):
        tensrun.extract("no such model", "A text.", complex)
    with pytest.raises(TypeError, match="schema: extract makes its own"):
        tensrun.extract("no such model", "A text.", Item, schema={})
    with pytest.raises(ValueError, match="no text and no picture"):
        tensrun.extract("no such model", " ", Item)


def test_a_real_answer(tiny):
    """The tiny model writes nonsense, but nonsense of the right form."""
    assert tensrun.extract(tiny, "A text.", Literal["bug", "refund"], **CPU) in ("bug", "refund")


def test_a_tool_takes_dates_and_nulls():
    def book(day: date, nights: int = 2) -> None: ...

    call, wrong = Tools([book], None, False).read({"id": "1", "function": {"name": "book", "arguments": '{"day": "2027-03-09", "nights": null}'}})
    assert wrong is None and call.arguments == {"day": date(2027, 3, 9)}


def test_a_schema_is_shown_after_the_question(tiny, answers):
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    shown = f"Answer as JSON, on one line, that fits this schema:\n{json.dumps(schema)}"
    answers.says = {"name": "Mole"}
    chat = tensrun.chat(tiny, system="You are Ratty.", **CPU)
    assert json.loads(chat.say("Who came to the river?", schema=schema)) == {"name": "Mole"}
    messages, request = answers.asked
    assert request["json_schema"] == schema
    assert messages == [{"role": "system", "content": "You are Ratty."}, {"role": "user", "content": f"Who came to the river?\n\n{shown}"}]
    # It is not kept, and the next question has none.
    assert [m["content"] for m in chat.messages] == ["You are Ratty.", "Who came to the river?", '{"name": "Mole"}']
    chat.say("And then?")
    assert [m["content"] for m in answers.asked[0]] == ["You are Ratty.", "Who came to the river?", '{"name": "Mole"}', "And then?"]
    # Given to the chat, it is for every question.
    chat = tensrun.chat(tiny, schema=schema, **CPU)
    for question in ("One?", "Two?"):
        chat.say(question)
        assert answers.asked[0][-1]["content"] == f"{question}\n\n{shown}"
    assert answers.asked[0][0]["content"] == "One?"


def test_extract_shows_its_schema_once(tiny, answers):
    answers.says = {"name": "lamp", "price": 24}
    tensrun.extract(tiny, "A lamp for 24.", Item, **CPU)
    assert json.dumps(answers.asked[0]).count("fits this schema") == 1 and answers.asked[0][-1]["content"] == "A lamp for 24."


def test_a_schema_with_a_picture(tiny, answers, tmp_path):
    (tmp_path / "a.png").write_bytes(b"\x89PNG")
    chat = tensrun.chat(tiny, **CPU)
    chat._sees = True
    answers.says = {"what": "a boat"}
    chat.say("What is it?", images=tmp_path / "a.png", schema={"type": "object"})
    parts = answers.asked[0][-1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "text", "text"] and parts[-1]["text"].endswith('{"type": "object"}')
    assert len(chat.messages[0]["content"]) == 2
