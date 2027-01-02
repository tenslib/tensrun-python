import asyncio
import json
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

import tensrun
from tensrun._tools import Tools, _plainer
from test_tools import calls, scripted, valid  # noqa: F401

CPU = {"device": "cpu"}
SERVER = [sys.executable, str(Path(__file__).parent / "mcp_server.py")]


@pytest.fixture(scope="module")
def river():
    with tensrun.mcp(SERVER) as server:
        yield server




def test_its_tools_are_functions(river):
    assert [t.__name__ for t in river.tools] == ["level", "launch", "who_is_there", "sink", "wait", "stop", "variable", "picture"]
    assert river["level"].__doc__ == "How high the river is at a place."
    assert river["level"](place="Cookham", unit="feet") == "Cookham: 4.6 feet"
    assert river["launch"](boats=[{"name": "Wagtail"}, {"name": "Moorhen", "seats": 4}]) == "6"
    assert river["who_is_there"]() == "Mole\nRatty"
    assert river["picture"]() == "the river\n(image, which can't be given to the model)"
    with pytest.raises(KeyError, match="no such tool. There are: level, launch"):
        river["fly"]
    assert "8 tools" in repr(river) and "level" in repr(river["level"])


def test_they_are_described_as_ours_are(river):
    level, launch = (t["function"] for t in Tools([river["level"], river["launch"]], None, False).request()["tools"])
    assert level == {
        "name": "level", "description": "How high the river is at a place.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["place"],
            "properties": {
                "place": {"type": "string"}, "unit": {"type": "string", "enum": ["metres", "feet"], "default": "metres"}, "day": {"type": "string"},
            },
        },
    }
    boat = launch["parameters"]["properties"]["boats"]["items"]      # in its place, and not a reference to it
    assert boat["properties"] == {"name": {"type": "string"}, "seats": {"type": "integer", "default": 2}} and boat["additionalProperties"] is False


@pytest.mark.parametrize("tool, given, says", [
    ("level", {}, "level: 'place' is a required property"),
    ("level", {"place": 3}, "level.place: 3 is not of type 'string'"),
    ("level", {"place": "Cookham", "unit": "miles"}, "level.unit: 'miles' is not one of"),
    ("level", {"place": "Cookham", "when": "now"}, "there is no when. There are: place, unit, day"),
    ("launch", {"boats": [{"seats": 1}]}, "launch.boats.0: 'name' is a required property"),
])
def test_what_does_not_fit_is_not_sent(river, tool, given, says):
    with pytest.raises((TypeError, ValueError), match=says):
        river[tool](**given)


def test_a_null_for_what_may_be_left_out(river):
    assert river["level"](place="Cookham", day=None, unit=None) == "Cookham: 1.4 metres"


def test_a_tool_that_fails(river):
    with pytest.raises(RuntimeError, match="sink"):
        river["sink"]()


def test_a_chat_uses_them_beside_functions(tiny, scripted, river):
    def boats() -> int:
        """How many boats there are."""
        return 3

    scripted.replies = [
        calls(("level", {"place": "Cookham"}), ("boats", {}), ("sink", {}), ("level", {"place": 1}), ("wait", {"seconds": 0})), "It's 1.4 metres.",
    ]
    chat = tensrun.chat(tiny, tools=[*river.tools, boats], allow=lambda call: call.name != "wait", **CPU)
    assert chat.say("How high is it?") == "It's 1.4 metres."
    told = [m["content"] for m in chat.messages if m["role"] == "tool"]
    assert told[:2] == ["Cookham: 1.4 metres", "3"]
    assert told[2].startswith("Error: RuntimeError: ") and told[3] == "Error: ValueError: level.place: 1 is not of type 'string'"
    assert told[4].startswith("Error: PermissionError")
    assert valid(chat.messages)


def test_an_async_program(tiny, scripted, river):
    async def main():
        scripted.replies = [calls(("level", {"place": "Cookham"})), "It's 1.4 metres."]
        chat = tensrun.chat(tiny, tools=river.tools, **CPU)
        assert await chat.asay("How high is it?") == "It's 1.4 metres."
        assert river["level"](place="Pangbourne") == "Pangbourne: 1.4 metres"      # by hand, with this thread's loop running

        scripted.replies = [calls(("wait", {"seconds": 3})), "Done."]
        asked = asyncio.create_task(chat.asay("Wait."))
        while not any(m[0][-1]["content"] == "Wait." for m in scripted.asked):
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        started = time.monotonic()
        asked.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asked
        assert time.monotonic() - started < 2

    asyncio.run(main())


def test_one_that_takes_too_long():
    with tensrun.mcp(SERVER) as server:
        server._timeout = 0.5       # of its answers alone: it may take longer to start
        with pytest.raises(TimeoutError, match="wait did not answer in 0.5 seconds"):
            server["wait"](seconds=1.5)


def test_one_that_stops(tiny, scripted):
    with tensrun.mcp(SERVER) as server:
        scripted.replies = [calls(("stop", {})), calls(("level", {"place": "Cookham"})), "It has gone."]
        chat = tensrun.chat(tiny, tools=server.tools, **CPU)
        results = [step for step in chat.steps("Stop.") if isinstance(step, tensrun.ToolResult)]
        assert [r.text for r in results] == [f"Error: ConnectionError: the MCP server of {n} has stopped" for n in ("stop", "level")]
        assert "over the weir" in results[0].error.__notes__[0]


def test_it_ends_with_the_block_and_with_the_program(tmp_path):
    with tensrun.mcp(SERVER) as server:
        level = server["level"]
    server.close()      # twice is no harm
    with pytest.raises(RuntimeError, match="closed"):
        level(place="Cookham")
    # A program that forgets to close it: neither is left behind.
    script = tmp_path / "forgets.py"
    script.write_text(f"import tensrun\nserver = tensrun.mcp({SERVER!r})\nprint(server['level'](place='Cookham'))\n", encoding="utf-8")
    done = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stdout.strip(), done.stderr) == (0, "Cookham: 1.4 metres", "")


def test_what_it_is_given_of_the_environment(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "the program's own")
    with tensrun.mcp(SERVER, env={"RIVER_KEY": "for the server"}) as server:
        assert server["variable"](name="SECRET_KEY") == "not set"
        assert server["variable"](name="RIVER_KEY") == "for the server"


def test_two_with_the_same_tools(river):
    with tensrun.mcp(SERVER, prefix="other_") as other:
        assert other["other_level"](place="Cookham") == "Cookham: 1.4 metres"
        assert len(Tools([*river.tools, *other.tools], None, False).request()["tools"]) == 16
    with pytest.raises(ValueError, match="two are named level.*prefix="):
        Tools([*river.tools, *river.tools], None, False)


def test_one_at_an_address():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    web = subprocess.Popen([*SERVER, str(port)], stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            with socket.socket() as there:
                if there.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        with tensrun.mcp(f"http://127.0.0.1:{port}/mcp", headers={"X-River": "yes"}) as server:
            assert server["level"](place="Cookham") == "Cookham: 1.4 metres"
    finally:
        web.kill()
        web.wait()
    with pytest.raises(ConnectionError, match=f"127.0.0.1:{port}"):
        tensrun.mcp(f"http://127.0.0.1:{port}/mcp")


def test_what_is_no_server():
    with pytest.raises(ConnectionError, match="(?s)it can't find its oars"):
        tensrun.mcp([sys.executable, "-c", "raise SystemExit(\"it can't find its oars\")"])
    started = time.monotonic()
    with pytest.raises(ConnectionError, match="did not answer as an MCP server in 1 seconds"):
        tensrun.mcp([sys.executable, "-c", "import time; time.sleep(60)"], timeout=1)
    assert time.monotonic() - started < 15
    with pytest.raises(FileNotFoundError, match="no program 'paddle-steamer'"):
        tensrun.mcp("paddle-steamer --fast")
    with pytest.raises(ValueError, match="a command that starts it"):
        tensrun.mcp("")
    with pytest.raises(TypeError, match="An address takes headers"):
        tensrun.mcp("https://example.org/mcp", env={})
    with pytest.raises(TypeError, match="A command takes env"):
        tensrun.mcp(SERVER, headers={})


def test_without_the_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "mcp", None)
    with pytest.raises(ImportError, match=r'pip install "tensrun\[mcp\]"'):
        tensrun.mcp(SERVER)


def test_the_words_of_a_command():
    with tensrun.mcp(f'python "{SERVER[1]}"') as server:       # this Python, wherever another is first on the PATH
        assert len(server.tools) == 8


def test_schemas_of_other_peoples():
    node = {"type": "object", "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}}}
    recursive = {"type": "object", "properties": {"top": {"$ref": "#/$defs/Node"}}, "$defs": {"Node": node}}
    assert _plainer(recursive)["$defs"] == {"Node": node}       # it can't be written out, and stays as it is
    plain = _plainer({
        "$schema": "x", "title": "Args", "type": "object", "required": ["title"],
        "properties": {
            "title": {"type": "string", "title": "Title"},      # a parameter called title is no title
            "many": {"anyOf": [{"type": "integer"}, {"type": "string"}, {"type": "null"}], "default": None},
            "one": {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}], "default": None, "description": "how many"},
        },
    })
    assert plain == {
        "type": "object", "required": ["title"], "additionalProperties": False,
        "properties": {
            "title": {"type": "string"}, "many": {"anyOf": [{"type": "integer"}, {"type": "string"}, {"type": "null"}]},
            "one": {"type": "integer", "minimum": 0, "description": "how many"},
        },
    }


@dataclass
class Level:
    place: str
    metres: float


def test_an_object_from_tools(tiny, scripted, river):
    scripted.replies = [calls(("level", {"place": "Cookham"})), "It's 1.4 metres.", '{"place": "Cookham", "metres": 1.4}']
    found = tensrun.extract(tiny, "How high is the river at Cookham?", Level, tools=river.tools, system="Be quick.", seed=1, **CPU)
    assert found == Level("Cookham", 1.4)
    (first, asked), _, (last, put) = scripted.asked
    assert first[0]["content"].startswith("Be quick.\n\nUse the tools to find out") and '"metres"' in first[0]["content"]
    assert first[1:] == [{"role": "user", "content": "How high is the river at Cookham?"}]
    assert "json_schema" not in asked and "tool_choice" not in asked and asked["tools"] == put["tools"]
    assert put["tool_choice"] == "none" and put["json_schema"]["required"] == ["place", "metres"] and put["seed"] == asked["seed"] == 1
    assert [m["role"] for m in last] == ["system", "user", "assistant", "tool", "assistant", "user"]      # with what the tool returned
    assert last[3]["content"] == "Cookham: 1.4 metres" and json.dumps(put["json_schema"]) in last[-1]["content"]


def test_an_object_from_tools_that_may_not_be_used(tiny, scripted, river):
    scripted.replies = [calls(("level", {"place": "Cookham"})), "I can't say.", '{"place": "Cookham", "metres": null}']
    with pytest.raises(ValueError, match="does not fit Level"):
        tensrun.extract(tiny, "How high is it?", Level, tools=river.tools, allow=lambda call: False, **CPU)
    scripted.replies = [calls(("level", {"place": "Cookham"}))]
    with pytest.raises(tensrun.TooManyRounds):
        tensrun.extract(tiny, "How high is it?", Level, tools=river.tools, max_rounds=2, **CPU)
