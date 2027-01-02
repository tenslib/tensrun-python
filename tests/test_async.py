import asyncio
import contextvars
import json
import threading
import time

import pytest
from test_tools import calls, scripted, valid  # noqa: F401

import tensrun

CPU = {"device": "cpu"}
# Letters until the context is full, which takes the tiny model a while.
FOREVER = {"grammar": "root ::= [a-z] root", "temperature": 0, "device": "cpu", "ctx": 2048}
SHORT = {"grammar": "root ::= [a-z]+", "temperature": 0, "max_tokens": 12}


def said(chat):
    return [(m["role"], m["content"]) for m in chat.messages]


def test_the_answers_are_says(tiny):
    async def program():
        chat = tensrun.chat(tiny, system="Be kind.", **CPU)
        whole = await chat.asay("One", **SHORT)
        pieces = [p async for p in chat.asay("Two", stream=True, **SHORT)]
        steps = [s async for s in chat.asteps("Three", **SHORT)]
        return whole, pieces, steps, said(chat), await tensrun.arun(tiny, "One", **SHORT, **CPU), [p async for p in tensrun.arun(tiny, "One", stream=True, **SHORT, **CPU)]

    whole, pieces, steps, messages, run, streamed = asyncio.run(program())
    chat = tensrun.chat(tiny, system="Be kind.", **CPU)
    assert [whole, "".join(pieces), "".join(steps)] == [chat.say(q, **SHORT) for q in ("One", "Two", "Three")] and len(pieces) > 1
    assert messages == said(chat)
    assert run == "".join(streamed) == tensrun.run(tiny, "One", **SHORT, **CPU)


def test_the_program_goes_on_meanwhile(tiny):
    async def program():
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.001)
                ticks += 1

        ticking = asyncio.create_task(tick())
        await tensrun.arun(tiny, "Hi", max_tokens=400, **FOREVER)
        ticking.cancel()
        return ticks

    assert asyncio.run(program()) > 5


def test_async_tools_run_on_the_programs_loop_and_plain_ones_beside_it(tiny, scripted):  # noqa: F811
    who = contextvars.ContextVar("who")
    seen = {}

    async def level(place: str) -> str:
        await asyncio.sleep(0.01)
        seen["level"] = asyncio.get_running_loop(), threading.current_thread(), who.get()
        return f"{place}: 0.8 m"

    def boats() -> int:
        seen["boats"] = threading.current_thread(), who.get()
        return 3

    async def program():
        who.set("Ratty")
        chat = tensrun.chat(tiny, tools=[level, boats], **CPU)
        scripted.replies = [calls(("level", {"place": "Henley"}), ("boats", {})), "Three boats."]
        assert await chat.asay("Can we row?") == "Three boats."
        assert seen == {"level": (asyncio.get_running_loop(), threading.main_thread(), "Ratty"), "boats": (seen["boats"][0], "Ratty")}
        assert seen["boats"][0] is not threading.main_thread()
        return chat.messages

    messages = asyncio.run(program())
    assert valid(messages) and [m["content"] for m in messages if m["role"] == "tool"] == ["Henley: 0.8 m", "3"]


def test_an_async_tool_in_a_plain_program_and_in_a_notebook(tiny, scripted):  # noqa: F811
    async def level(place: str) -> str:
        await asyncio.sleep(0)
        return f"{place}: 0.8 m"

    def ask():
        scripted.replies = [calls(("level", {"place": "Henley"})), "Yes."]
        chat = tensrun.chat(tiny, tools=[level], **CPU)
        assert chat.say("Can we row?") == "Yes."
        return chat.messages[2]["content"]

    async def cell():       # a notebook's loop runs already where its cells do
        return ask()

    assert ask() == asyncio.run(cell()) == "Henley: 0.8 m"


def test_an_async_tools_error_is_told_or_raised(tiny, scripted):  # noqa: F811
    async def level() -> str:
        raise OSError("no such river")

    async def program(**how):
        scripted.replies = [calls(("level", {})), "Sorry."]
        chat = tensrun.chat(tiny, tools=[level], **how, **CPU)
        return await chat.asay("Hi"), chat.messages[2]["content"]

    assert asyncio.run(program()) == ("Sorry.", "Error: OSError: no such river")
    with pytest.raises(OSError, match="no such river"):
        asyncio.run(program(raise_tool_errors=True))


def test_allow_may_be_async(tiny, scripted):  # noqa: F811
    made = []

    def send(to: str) -> str:
        made.append(to)
        return "sent"

    async def ask_first(call):
        await asyncio.sleep(0)
        return call.arguments["to"] == "Mole"

    async def program():
        scripted.replies = [calls(("send", {"to": "Mole"}), ("send", {"to": "Weasel"})), "Done."]
        return await tensrun.chat(tiny, tools=[send], allow=ask_first, **CPU).asay("Invite them.")

    assert asyncio.run(program()) == "Done." and made == ["Mole"]
    scripted.replies = [calls(("send", {"to": "Otter"})), "Done."]
    assert tensrun.chat(tiny, tools=[send], allow=ask_first, **CPU).say("Invite Otter.") == "Done." and made == ["Mole"]

    async def maybe(call):
        return "yes"

    scripted.replies = [calls(("send", {"to": "Otter"})), "Done."]
    with pytest.raises(TypeError, match="True or False"):
        tensrun.chat(tiny, tools=[send], allow=maybe, **CPU).say("Invite Otter.")


def test_leaving_at_a_call_means_it_is_not_made(tiny, scripted):  # noqa: F811
    made = []

    def send() -> None:
        made.append(1)

    async def program():
        scripted.replies = [calls(("send", {}), text="Well, "), "And then?"]
        chat = tensrun.chat(tiny, tools=[send], **CPU)
        async for step in chat.asteps("Send it."):
            if isinstance(step, tensrun.ToolCall):
                break
        await asyncio.sleep(0.05)
        assert made == [] and valid(chat.messages) and chat.messages[1]["content"] == "Well, "
        assert await chat.asay("Hello?") == "And then?"
        assert valid(chat.messages) and chat.messages[-2]["content"] == "Hello?"

    asyncio.run(program())


@pytest.mark.parametrize("held", [True, False])
def test_an_answer_that_is_left_is_remembered_and_the_next_follows(tiny, held):
    async def program():
        chat = tensrun.chat(tiny, **FOREVER)
        got = []

        async def leave(text):
            answer = chat.asay(text, stream=True)
            async for piece in answer:
                got.append(piece)
                break
            if not held:
                del answer
            return locals()

        first = await leave("One")
        await chat.asay("Two", max_tokens=5)
        second = await asyncio.create_task(leave("Three"))      # left by another task, which has ended
        await asyncio.wait_for(chat.asay("Four", max_tokens=5), 10)
        del first, second
        users = [c for r, c in said(chat) if r == "user"]
        assert users == ["One", "Two", "Three", "Four"] and said(chat)[1] == ("assistant", got[0]) and said(chat)[5] == ("assistant", got[1])

    asyncio.run(program())


def test_messages_to_one_chat_take_turns(tiny):
    async def program():
        chat = tensrun.chat(tiny, **CPU)
        answers = await asyncio.gather(*(chat.asay(f"Number {n}", **SHORT) for n in range(5)))
        assert said(chat) == [m for n in range(5) for m in (("user", f"Number {n}"), ("assistant", answers[n]))]
        # And two chats with the same model.
        others = [tensrun.chat(chat.model) for _ in range(3)]
        assert len(await asyncio.gather(*(c.asay("Hi", **SHORT) for c in others))) == 3
        return chat

    chat = asyncio.run(program())
    asyncio.run(asyncio.wait_for(chat.asay("In another loop", **SHORT), 10))
    assert len(chat.messages) == 12


def test_a_message_that_is_cancelled_stops_and_is_not_remembered(tiny):
    async def program():
        chat = tensrun.chat(tiny, **FOREVER)
        await chat.asay("Hi", max_tokens=3)
        before = said(chat)
        for ask in (lambda: chat.asay("Go on"), lambda: collect(chat.asay("Go on", stream=True)), lambda: collect(chat.asteps("Go on"))):
            began = time.monotonic()
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.02):
                    await ask()
            assert time.monotonic() - began < 1 and said(chat) == before
        # One that waits for its turn, in the chat and for the model.
        other = tensrun.chat(chat.model)
        long = asyncio.create_task(chat.asay("Go on"))
        await asyncio.sleep(0.01)
        for c in (chat, other):
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(c.asay("Me too", max_tokens=3), 0.02)
        assert other.messages == []
        long.cancel()
        with pytest.raises(asyncio.CancelledError):
            await long
        assert said(chat) == before and len(await chat.asay("Still there?", max_tokens=3)) == 3

    asyncio.run(program())


async def collect(answer):
    return [piece async for piece in answer]


@pytest.mark.parametrize("kind", ["async", "plain"])
def test_cancelled_while_a_tool_runs(tiny, scripted, kind):  # noqa: F811
    happened = []

    async def wait_async() -> str:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            happened.append("cancelled")
            raise
        return "waited"

    def wait_plain() -> str:
        time.sleep(0.2)
        happened.append("waited")
        return "waited"

    tool = wait_async if kind == "async" else wait_plain

    async def program():
        scripted.replies = [calls((tool.__name__, {}), (tool.__name__, {})), "Never said."]
        chat = tensrun.chat(tiny, tools=[tool], **CPU)
        began = time.monotonic()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await chat.asay("Wait.")
        await asyncio.sleep(0)
        # Once, and the second call was not made. What was done is remembered, and the conversation can go on.
        assert happened == ["cancelled" if kind == "async" else "waited"] and time.monotonic() - began < 2
        assert valid(chat.messages) and len(chat.messages) == 4 and len(scripted.asked) == 1
        scripted.replies = ["Hello."]
        assert await chat.asay("Hi") == "Hello."

    asyncio.run(program())


def test_mistakes_are_said_when_asked(tiny):
    async def program():
        chat = tensrun.chat(tiny, **CPU)
        with pytest.raises(TypeError, match="temprature"):
            chat.asay("Hi", temprature=1)
        with pytest.raises(TypeError, match="temprature"):
            await tensrun.arun(tiny, "Hi", temprature=1)
        with pytest.raises(tensrun.ModelNotFound):
            await tensrun.arun("no such model", "Hi")
        with pytest.raises(tensrun.RequestError):
            await chat.asay("Hi", temperature="warm")
        assert chat.messages == []
        assert json.loads(json.dumps(chat.messages)) == []

    asyncio.run(program())


def test_an_async_program_isnt_held_up_by_opening_a_model(tiny, monkeypatch):
    import tensrun._chat as module

    real, let = module.open_model, threading.Event()

    def slow(*given, **how):
        let.wait(5)
        return real(*given, **how)

    monkeypatch.setattr(module, "open_model", slow)

    async def program():
        began = time.monotonic()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await tensrun.arun(tiny, "Hi", **SHORT, **CPU)
        assert time.monotonic() - began < 2
        let.set()
        assert len(await tensrun.arun(tiny, "Hi", **SHORT, **CPU)) == 12

    asyncio.run(program())
    for thread in threading.enumerate():
        if thread.name.startswith("tensrun"):
            thread.join(5)
            assert not thread.is_alive()
