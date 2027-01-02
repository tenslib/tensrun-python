"""A program as people write them, which is never run: `make types` reads it, for what the type hints promise to editors and type checkers."""

from dataclasses import dataclass
from collections.abc import Iterator
import numpy as np
import tensrun

@dataclass
class Person:
    name: str
    age: int | None = None

def weather(city: str) -> str:
    """The weather in a city."""
    return "sunny"

answer: str = tensrun.run("m", "Hi", temperature=0.2, images=["a.jpg"])
pieces: Iterator[str] = tensrun.run("m", "Hi", stream=True)
def either(live: bool) -> None:
    got = tensrun.run("m", "Hi", stream=live)
    for piece in [got] if isinstance(got, str) else got:
        print(piece)
chat = tensrun.chat("m", system="s", tools=[weather], allow=lambda call: call.name == "weather", when_full="forget")
said: str = chat.say("Hi", schema={"type": "object"})
for step in chat.steps("Hi"):
    if isinstance(step, tensrun.ToolCall):
        print(step.name, step.arguments)
    elif isinstance(step, tensrun.ToolResult):
        print(step.text)
person: Person = tensrun.extract("m", "Sam is 30.", Person)
people: list[Person] = tensrun.extract("m", "Sam is 30.", list[Person])
vectors = tensrun.embed("m", ["a", "b"], numpy=True)
print(float((vectors @ vectors[0]).max()), np.argsort(vectors[0]))
plain: list[list[float]] = tensrun.embed("m", ["a", "b"])
one: list[float] = tensrun.embed("m", "a")
for r in tensrun.rerank("m", "q", ["a"]):
    print(r)
for model in tensrun.models("gemma"):
    print(model.size / 1e9, model.quant, model.path.name)
with tensrun.serve("m", port=9000) as server:
    print(server.url)

with tensrun.mcp("python -m some_server", env={"KEY": "k"}, timeout=5) as tools:
    height: str = tools["level"](place="Cookham")
    tensrun.chat("m", tools=[*tools.tools, weather])
    asked: int = tensrun.extract("m", "How many?", int, tools=tools.tools, allow=lambda call: True)


async def level(place: str) -> str:
    """How high the river is."""
    return f"{place}: 0.8 m"


async def ask_first(call: tensrun.ToolCall) -> bool:
    return call.name == "level"


async def program() -> None:
    whole: str = await tensrun.arun("m", "Hi", thinking=False)
    async for piece in tensrun.arun("m", "Hi", stream=True):
        whole += piece
    talk = tensrun.chat("m", tools=[level, weather], allow=ask_first)
    whole = await talk.asay("Hi", temperature=0)
    async for piece in talk.asay("Hi", stream=True):
        whole += piece
    async for step in talk.asteps("Hi"):
        if isinstance(step, tensrun.ToolCall):
            print(step.arguments)
