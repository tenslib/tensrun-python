import dataclasses
import enum
import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired, Optional, TypedDict

import pytest
import tenslib

import tensrun
from tensrun._async import Waiter
from tensrun._tools import Tools

CPU = {"device": "cpu"}


class Colour(enum.Enum):
    RED = "red"
    BLUE = "blue"


@dataclasses.dataclass
class Place:
    """Somewhere on a map."""

    city: str
    zoom: int = 3


class Options(TypedDict):
    deep: bool
    note: NotRequired[str]


def described(function):
    (tool,) = Tools([function], None, False).request()["tools"]
    return tool["function"]


def read(function, **arguments):
    call, wrong = Tools([function], None, False).read({"id": "1", "function": {"name": function.__name__, "arguments": json.dumps(arguments)}})
    if wrong:
        raise wrong
    return call.arguments


@pytest.fixture
def scripted(monkeypatch):
    """A model that replies as it is told to: a text, or a list of calls ``(name, arguments)`` with a text before them if any. What
    it was asked is in ``asked``."""

    class Script:
        def __init__(self):
            self.replies, self.asked, self.open = [], [], 0

    script = Script()

    class Stream:
        def __init__(self, reply):
            text, calls, finish = reply if isinstance(reply, tuple) else (reply, [], None)
            made = [
                {"id": f"call{len(script.asked)}{i}", "type": "function", "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}}
                for i, (n, a) in enumerate(calls)
            ]
            self.text, self.reply = text, None
            self.whole = tenslib.Reply(text, tool_calls=made, finish_reason=finish or ("tool_calls" if made else "stop"))

        def __enter__(self):
            script.open += 1
            return self

        def __exit__(self, *_):
            script.open -= 1

        def close(self):
            pass

        def __iter__(self):
            for word in re.findall(r"\S+\s*", self.text):
                yield tenslib.Piece("answer", word)
            for call in self.whole.tool_calls:
                yield tenslib.Piece("tool_call", call["function"]["arguments"], 0, call["id"], call["function"]["name"])
            self.reply = self.whole

    def chat(self, messages, *, stream, **request):
        script.asked.append((json.loads(json.dumps(messages)), request))
        reply = script.replies.pop(0) if len(script.replies) > 1 else script.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return Stream(reply)

    monkeypatch.setattr(tenslib.Model, "chat", chat)
    return script


def calls(*made, text="", finish=None):
    return text, list(made), finish


def valid(messages):
    """Whether every call among the messages has its result right after, as a model's template needs."""
    waiting = []
    for m in messages:
        if m["role"] == "tool":
            assert m["tool_call_id"] == waiting.pop(0) and isinstance(m["content"], str)
            continue
        assert waiting == []
        waiting = [c["id"] for c in m.get("tool_calls", [])]
    assert waiting == []
    return True


def test_a_function_is_described_by_what_python_knows_of_it():
    def forecast(city: str, days: Annotated[int, "1 to 7"] = 1, unit: Literal["celsius", "fahrenheit"] = "celsius") -> str:
        """The weather forecast for a city.

        In whole degrees."""
        return ""

    assert described(forecast) == {
        "name": "forecast",
        "description": "The weather forecast for a city.\n\nIn whole degrees.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer", "description": "1 to 7", "default": 1},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    }


def test_hints_become_schemas_and_values_become_what_the_hints_say():
    def f(
        a: float, b: list[Place], c: dict[str, int], d: Colour, n: str | None, e: Optional[Place] = None, g: Options = None, h: set[int] = None,
        i: Path = Path("."), j: tuple[str, ...] = (), k: int | str = 0, l: Any = None, m: list = None,
    ): ...

    p = described(f)["parameters"]["properties"]
    place = {
        "type": "object", "properties": {"city": {"type": "string"}, "zoom": {"type": "integer"}}, "required": ["city"],
        "additionalProperties": False, "description": "Somewhere on a map.",
    }
    assert p["a"] == {"type": "number"} and p["b"] == {"type": "array", "items": place}
    assert p["c"] == {"type": "object", "additionalProperties": {"type": "integer"}} and p["d"] == {"type": "string", "enum": ["red", "blue"]}
    # What may be left out needs no null, and a type is said wherever there is one: templates read no more than that.
    assert p["e"] == {**place, "default": None} and p["k"] == {"type": ["integer", "string"], "default": 0}
    assert "anyOf" not in json.dumps(p)
    assert p["n"] == {"type": ["string", "null"]}
    assert p["i"] == {"type": "string", "default": "."}
    assert p["g"]["required"] == ["deep"]
    made = read(
        f, a=1, b=[{"city": "Rome"}], c={"x": 2}, d="blue", n=None, e={"city": "Oslo", "zoom": 1}, g={"deep": True}, h=[1, 1], i="x/y", j=["q"], k="1",
    )
    assert made == {
        "a": 1.0, "b": [Place("Rome")], "c": {"x": 2}, "d": Colour.BLUE, "n": None, "e": Place("Oslo", 1), "g": {"deep": True}, "h": {1}, "i": Path("x/y"),
        "j": ("q",), "k": "1",
    }
    assert type(made["a"]) is float
    assert read(f, a=1, b=[], c={}, d="red", n="", e=None, k=5)["k"] == 5


@pytest.mark.parametrize("wrong", [{}, {"n": "3"}, {"n": 1.5}, {"n": True}, {"n": None}, {"n": 1, "x": 2}, {"n": 1, "c": "green"}, {"n": 1, "s": 5}])
def test_arguments_that_do_not_fit_are_refused(wrong):
    def f(n: int, c: Colour = Colour.RED, s: str = ""): ...

    assert read(f, n=3.0) == {"n": 3}
    with pytest.raises((TypeError, ValueError)):
        read(f, **wrong)


def test_a_pydantic_model_is_a_hint():
    pydantic = pytest.importorskip("pydantic")

    class Town(pydantic.BaseModel):
        name: str

    class Trip(pydantic.BaseModel):
        towns: list[Town]

    def plan(trip: Trip): ...

    schema = described(plan)["parameters"]["properties"]["trip"]
    assert "$" not in json.dumps(schema) and schema["properties"]["towns"]["items"]["properties"]["name"]["type"] == "string"
    assert read(plan, trip={"towns": [{"name": "Rome"}]}) == {"trip": Trip(towns=[Town(name="Rome")])}
    with pytest.raises(ValueError):
        read(plan, trip={"towns": 3})


@dataclasses.dataclass
class Endless:
    inner: "Endless | None" = None


def test_what_cannot_be_a_tool_is_said_when_it_is_given():
    def no_hint(city): ...
    def any_number(*city: str): ...
    def odd(when: complex): ...
    def pair(p: tuple[int, str]): ...
    def endless(e: Endless): ...
    def unknown(x: "Nowhere"): ...  # noqa: F821
    async def later():
        yield

    for tool, says in (
        (no_hint, "no_hint: the parameter city has no type hint, such as city: str"), (any_number, "no name"), (odd, "complex"), (pair, "tuple"),
        (endless, "holds itself"), (unknown, "Nowhere"), (later, "yields"), (lambda: 1, "not a function"), (Place, "not a function"),
        ({"type": "function"}, "tensrun.load"), ("f", "not a function"),
    ):
        # The name is of no model: the tools are looked at first.
        with pytest.raises(TypeError, match=says):
            tensrun.chat("plum", tools=[tool])
    with pytest.raises(TypeError, match=r"tools=\[get_weather\]"):
        tensrun.chat("plum", tools=no_hint)
    with pytest.raises(ValueError, match="two are named"):
        tensrun.chat("plum", tools=[described_twice, described_twice])
    with pytest.raises(ValueError, match="max_rounds"):
        tensrun.chat("plum", max_rounds=0)


def described_twice(): ...


class Shopping:
    def __init__(self):
        self.list = {}

    def add(self, item: str, count: int = 1) -> None:
        """Puts something on the shopping list."""
        self.list[item] = self.list.get(item, 0) + count

    def items(self) -> dict[str, int]:
        """What is on the list."""
        return self.list


def test_say_calls_what_the_model_asks_for_and_returns_its_text(scripted):
    shopping = Shopping()
    chat = tensrun.chat("apple", tools=[shopping.add, shopping.items], **CPU)
    scripted.replies = [
        calls(("add", {"item": "milk"}), ("add", {"item": "eggs", "count": 6}), text="Right."), calls(("items", {})), "Done.",
    ]
    assert chat.say("Milk and six eggs.", temperature=0) == "Right.\n\nDone."
    assert shopping.list == {"milk": 1, "eggs": 6}
    assert [m["role"] for m in chat.messages] == ["user", "assistant", "tool", "tool", "assistant", "tool", "assistant"] and valid(chat.messages)
    assert [m["content"] for m in chat.messages[1:]] == ["Right.", "null", "null", None, '{"milk": 1, "eggs": 6}', "Done."]
    assert chat.reply.content == "Done." and json.loads(json.dumps(chat.messages)) == chat.messages
    # Each round is asked with the message's settings and the tools, and with all that came before.
    assert all(r["temperature"] == 0 and len(r["tools"]) == 2 and r["parallel_tool_calls"] for _, r in scripted.asked)
    assert scripted.asked[2][0] == chat.messages[:-1]


def test_without_tools_a_request_is_as_it_was(scripted):
    scripted.replies = ["Hello"]
    tensrun.run("apple", "Hi", **CPU)
    assert scripted.asked[0][1] == {}


def test_run_and_stream_have_tools_too(scripted):
    shopping = Shopping()
    scripted.replies = [calls(("add", {"item": "milk"})), "All done"]
    assert list(tensrun.run("apple", "Milk.", tools=[shopping.add], stream=True, **CPU)) == ["All ", "done"]
    assert shopping.list == {"milk": 1}


def test_steps_show_a_call_before_and_after(scripted):
    shopping = Shopping()
    chat = tensrun.chat("apple", tools=[shopping.add], **CPU)
    scripted.replies = [calls(("add", {"item": "milk"}), text="Right."), "Done."]
    seen = []
    for step in chat.steps("Milk."):
        seen.append((step, dict(shopping.list)))
    (first, _), (call, before), (result, after), (last, _) = seen
    assert (first, last) == ("Right.", "Done.")
    assert isinstance(call, tensrun.ToolCall) and str(call) == "add(item='milk')" and before == {}
    assert isinstance(result, tensrun.ToolResult) and result.call is call and result.error is None and after == {"milk": 1}


def test_leaving_at_a_call_means_it_is_not_made(scripted):
    shopping = Shopping()
    chat = tensrun.chat("apple", tools=[shopping.add], **CPU)
    scripted.replies = [calls(("add", {"item": "milk"}), ("add", {"item": "eggs"})), "Done."]
    for step in chat.steps("Milk and eggs."):
        if isinstance(step, tensrun.ToolCall) and step.arguments["item"] == "eggs":
            break
    assert shopping.list == {"milk": 1} and valid(chat.messages)
    assert [m["content"] for m in chat.messages[2:]] == ["null", "Error: the program stopped before this call"]
    assert chat.say("Go on.") == "Done."


def test_allow_says_no_before_the_call(scripted):
    shopping, seen = Shopping(), []

    def allow(call):
        seen.append(call)
        return call.arguments.get("count", 1) < 5

    chat = tensrun.chat("apple", tools=[shopping.add], allow=allow, raise_tool_errors=True, **CPU)
    scripted.replies = [calls(("add", {"item": "milk"}), ("add", {"item": "eggs", "count": 6}), ("add", {"thing": 1})), "Sorry."]
    results = [s for s in chat.steps("Buy.") if isinstance(s, tensrun.ToolResult)]
    # It is asked only about calls that could be made; and a no is no fault of the tool, to be raised.
    assert shopping.list == {"milk": 1} and [c.arguments for c in seen] == [{"item": "milk"}, {"item": "eggs", "count": 6}]
    assert [type(r.error) for r in results] == [type(None), PermissionError, TypeError]
    assert "not allowed" in chat.messages[3]["content"] and "missing item" in chat.messages[4]["content"]


@pytest.mark.parametrize("answer", [None, "yes", 1])
def test_allow_says_yes_only_with_true(scripted, answer):
    shopping = Shopping()
    chat = tensrun.chat("apple", tools=[shopping.add], allow=lambda call: answer, **CPU)
    scripted.replies = [calls(("add", {"item": "milk"}))]
    with pytest.raises(TypeError, match="True or False"):
        chat.say("Milk.")
    assert shopping.list == {} and valid(chat.messages)


def fails(x: int) -> int:
    raise RuntimeError("no luck")


def test_a_tools_exception_is_told_to_the_model_or_raised(scripted):
    scripted.replies = [calls(("fails", {"x": 1})), "It failed."]
    chat = tensrun.chat("apple", tools=[fails], **CPU)
    assert chat.say("Try.") == "It failed." and chat.messages[2]["content"] == "Error: RuntimeError: no luck"
    scripted.replies = [calls(("fails", {"x": 1})), "It failed."]
    chat = tensrun.chat("apple", tools=[fails], raise_tool_errors=True, **CPU)
    with pytest.raises(RuntimeError, match="no luck"):
        chat.say("Try.")
    # What was done is remembered, and the chat can go on.
    assert [m["role"] for m in chat.messages] == ["user", "assistant", "tool"] and valid(chat.messages)
    assert chat.say("Never mind.") == "It failed."


def test_what_the_model_gets_wrong_is_told_to_it(scripted):
    for wrong in (("nothing", {}), ("fails", {"x": "1"}), ("fails", "{"), ("fails", "[1]")):
        scripted.replies = [calls(wrong), "Oh."]
        chat = tensrun.chat("apple", tools=[fails], raise_tool_errors=True, **CPU)
        assert chat.say("Try.") == "Oh." and chat.messages[2]["content"].startswith("Error: ") and valid(chat.messages)
        # A template takes no arguments that are not a JSON object: they would end the conversation.
        assert isinstance(json.loads(chat.messages[1]["tool_calls"][0]["function"]["arguments"]), dict)


def test_ctrl_c_in_a_tool_ends_it_all(scripted):
    def slow() -> None:
        raise KeyboardInterrupt

    chat = tensrun.chat("apple", tools=[slow], **CPU)
    scripted.replies = [calls(("slow", {}), ("slow", {}))]
    with pytest.raises(KeyboardInterrupt):
        chat.say("Go.")
    assert valid(chat.messages) and len(chat.messages) == 4


def test_a_model_that_never_answers_is_stopped(scripted):
    shopping = Shopping()
    chat = tensrun.chat("apple", tools=[shopping.add], max_rounds=3, **CPU)
    scripted.replies = [calls(("add", {"item": "milk"}))]
    with pytest.raises(tensrun.TooManyRounds, match="max_rounds"):
        chat.say("Milk.")
    assert shopping.list == {"milk": 3} and valid(chat.messages) and len(chat.messages) == 7


def test_an_empty_answer_after_a_tool_is_asked_for_once_more_without_tools(scripted):
    shopping = Shopping()
    for last in ("It is on.", ""):
        scripted.replies, scripted.asked = [calls(("add", {"item": "milk"})), "", last], []
        chat = tensrun.chat("apple", tools=[shopping.add], **CPU)
        assert chat.say("Milk.") == last and len(scripted.asked) == 3 and "tools" not in scripted.asked[2][1]
        assert [m["role"] for m in chat.messages] == ["user", "assistant", "tool", "assistant"]
    # Not where no tool was called.
    scripted.replies, scripted.asked = [""], []
    assert tensrun.run("apple", "Hi", tools=[shopping.add], **CPU) == "" and len(scripted.asked) == 1


def test_calls_that_were_cut_off_are_not_made(scripted):
    shopping = Shopping()
    scripted.replies = [calls(("add", '{"item": "mi'), text="Right.", finish="length")]
    assert tensrun.run("apple", "Milk.", tools=[shopping.add], max_tokens=5, **CPU) == "Right." and shopping.list == {}


def test_a_message_that_fails_before_any_call_is_not_remembered_and_one_after_is(scripted):
    shopping = Shopping()
    chat = tensrun.chat("apple", tools=[shopping.add], **CPU)
    scripted.replies = [tenslib.RequestError("no")]
    with pytest.raises(tensrun.RequestError):
        chat.say("Milk.")
    assert chat.messages == []
    scripted.replies = [calls(("add", {"item": "milk"})), tenslib.RequestError("no")]
    with pytest.raises(tensrun.RequestError):
        chat.say("Milk.")
    assert len(chat.messages) == 3 and valid(chat.messages)


def test_a_tool_may_ask_the_same_model(scripted):
    def ask(question: str) -> str:
        assert scripted.open == 0  # one request at a time
        return tensrun.run("apple", question)

    scripted.replies = [calls(("ask", {"question": "Why?"})), "Because.", "Because of that."]
    chat = tensrun.chat("apple", tools=[ask], **CPU)
    assert chat.say("Ask.") == "Because of that." and chat.messages[2]["content"] == "Because."


@pytest.mark.parametrize(
    "value, text",
    [("as is", "as is"), (None, "null"), (Place("K\u00f6ln"), '{"city": "K\u00f6ln", "zoom": 3}'), ({"p": Path("x")}, '{"p": "x"}'), ([Colour.RED], '["red"]'), ({1}, "[1]")],
)
def test_results_are_text_or_json(value, text):
    def give() -> Any:
        return value

    result, _ = Tools([give], None, False).run(tensrun.ToolCall("give", {}), None, Waiter())
    assert result.text == text and result.value is value


def test_a_result_that_is_no_json_is_the_tools_error():
    def give() -> Any:
        return object()

    result, _ = Tools([give], None, False).run(tensrun.ToolCall("give", {}), None, Waiter())
    assert isinstance(result.error, TypeError) and "object" in result.text


def test_a_conversation_can_be_saved_and_carried_on(tiny, scripted):
    """``messages`` is JSON as it stands, with the calls of tools in it, and another chat goes on from it."""

    def add(item: str) -> int:
        return 1

    scripted.replies = [calls(("add", {"item": "K\u00f6ln"})), "Done.", "Bread."]
    chat = tensrun.chat(tiny, system="Be brief.", tools=[add], **CPU)
    chat.say("Add it.")
    later = tensrun.chat(tiny, **CPU)
    later.messages = json.loads(json.dumps(chat.messages))
    assert later.messages == chat.messages
    assert later.say("What was it?") == "Bread."
    assert scripted.asked[-1][0] == [*chat.messages, {"role": "user", "content": "What was it?"}]
