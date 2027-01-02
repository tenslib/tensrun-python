"""An MCP server for the tests: ``python mcp_server.py``, or with a port to serve at an address."""

import os
import sys
import time
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent
from pydantic import BaseModel

server = MCPServer("river")


class Boat(BaseModel):
    name: str
    seats: int = 2


@server.tool()
def level(place: str, unit: Literal["metres", "feet"] = "metres", day: str | None = None) -> str:
    """How high the river is at a place."""
    return f"{place}: {1.4 if unit == 'metres' else 4.6} {unit}{f' on {day}' if day else ''}"


@server.tool()
def launch(boats: list[Boat]) -> int:
    """Puts boats in the water, and says how many people they hold."""
    return sum(boat.seats for boat in boats)


@server.tool(name="who-is.there")
def who() -> list[str]:
    return ["Mole", "Ratty"]


@server.tool()
def sink() -> str:
    """Goes wrong."""
    raise ValueError("there is a hole in it")


@server.tool()
def wait(seconds: float) -> str:
    """Takes its time."""
    time.sleep(seconds)
    return "done"


@server.tool()
def stop() -> str:
    """Ends the server."""
    print("over the weir", file=sys.stderr, flush=True)
    os._exit(3)


@server.tool()
def variable(name: str) -> str:
    """An environment variable."""
    return os.environ.get(name, "not set")


@server.tool()
def picture() -> list[TextContent | ImageContent]:
    """A picture of the river."""
    return [TextContent(type="text", text="the river"), ImageContent(type="image", data="AAAA", mime_type="image/png")]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        server.run(transport="streamable-http", port=int(sys.argv[1]))
    else:
        server.run()
