"""Tools from MCP servers: programs, or addresses, that offer tools to any program that speaks MCP (the Model Context Protocol).

The protocol is the package ``mcp``'s, which is only needed here (``pip install "tensrun[mcp]"``). It is ``async``, and a connection
belongs to the event loop it was opened on. So each server has a loop of its own, on a thread of its own, and its tools are ordinary
functions that ask that thread: they work in any program, ``async`` or not."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, Any

from tensrun._async import Waiter
from tensrun._tools import Ready

if TYPE_CHECKING:  # it is only needed by who uses it
    from mcp import Client

# The codes of mcp's errors. (They have classes of their own in its later versions.)
_CLOSED, _TIMED_OUT = -32000, -32001
_NEEDED = 'tools from MCP servers need the package mcp, in version 2: pip install "tensrun[mcp]"'


def mcp(
    server: str | Sequence[str], *, env: Mapping[str, str] | None = None, headers: Mapping[str, str] | None = None, prefix: str = "",
    timeout: float = 60,
) -> Server:
    """Connects to an MCP server, and returns at once with its tools: ``chat(model, tools=server.tools)``.

    ``server``: a command that starts one (``"uvx mcp-server-time"``, or a list of its words), which then runs until ``close()``, the
    end of a ``with`` block, or the end of the program; or the address of one that runs already (``"https://..."``). ``python`` as the
    first word is the Python that runs this program, which has the packages you installed beside tensrun.

    ``env``: environment variables for the command, such as a key it needs. It gets few of the program's own: where the home folder
    and programs are, and not your other keys. ``headers``: the same for an address, such as ``{"Authorization": "Bearer ..."}``.
    ``prefix``: put before the names of its tools, where two servers have tools of the same name. ``timeout``: for how many seconds to
    wait for it to start, and for each answer. The first start of a command that downloads itself may take longer.

    A server is somebody's program, which can do whatever yours can: start only what you trust, and use ``allow`` for tools that
    change things. One that does not start raises ``ConnectionError``, with what it printed."""
    return Server(server, env, headers, prefix, timeout)


class Tool:
    """A tool of a server: call it with named arguments, and it returns the answer as text. (A model's calls go past ``__call__``, by
    ``_ready``, so that they can be cancelled.)"""

    def __init__(self, server: Server, name: str, called: str, about: str, schema: dict[str, Any]) -> None:
        self.__name__ = self.__qualname__ = name
        self.__doc__ = about
        self._server = server
        self._ready = Ready(name, about, schema, lambda **arguments: server._answer(called, arguments))

    def __call__(self, **arguments: Any) -> str:
        answer: str = Waiter().wait(self._ready.call(**self._ready.read(arguments)))
        return answer

    def __repr__(self) -> str:
        return f"<tool {self.__name__} of {self._server!r}>"


class Server:
    """An MCP server that this program is connected to (``mcp`` makes one). ``tools`` are all its tools, and ``server["name"]`` is one."""

    def __init__(
        self, server: str | Sequence[str], env: Mapping[str, str] | None, headers: Mapping[str, str] | None, prefix: str, timeout: float,
    ) -> None:
        address = server if isinstance(server, str) and server.startswith(("http://", "https://")) else None
        command = [] if address else _words(server)
        if address and env is not None:
            raise TypeError("env is for a server that is started by a command. An address takes headers")
        if not address and headers is not None:
            raise TypeError("headers are for a server at an address. A command takes env")
        try:
            from mcp import Client  # noqa: F401
        except ImportError as e:  # not there, or version 1, which has none
            raise ImportError(_NEEDED) from e
        self.tools: list[Callable[..., str]] = []
        self._what = server if isinstance(server, str) else " ".join(map(str, server))
        self._timeout = timeout
        self._client: Client | None = None
        # What the server prints beside the protocol: shown where it fails, and otherwise nobody's business.
        self._printed = tempfile.TemporaryFile()
        self._loop = asyncio.new_event_loop()
        self._closing = asyncio.Event()
        self._closed = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop.run_forever, name="tensrun-mcp", daemon=True)
        self._thread.start()
        opened: concurrent.futures.Future[list[Any]] = concurrent.futures.Future()
        self._held = asyncio.run_coroutine_threadsafe(self._hold(address, command, env, headers, opened), self._loop)
        atexit.register(self.close)
        try:
            found = opened.result(timeout)
            self.tools += [Tool(self, prefix + _name(t.name), t.name, t.description or t.title or "", t.input_schema) for t in found]
        except concurrent.futures.TimeoutError:
            failed = ConnectionError(self._failed(f"it did not answer as an MCP server in {timeout:g} seconds (timeout=)"))
            self.close()
            raise failed from None
        except OSError as e:  # it ended, or nobody is at the address
            failed = ConnectionError(self._failed(str(e)))
            self.close()
            raise failed from e
        except BaseException:
            self.close()
            raise

    async def _hold(
        self, address: str | None, command: list[str], env: Mapping[str, str] | None, headers: Mapping[str, str] | None,
        opened: concurrent.futures.Future[list[Any]],
    ) -> None:
        """Opens the connection, and holds it until it is to be closed: it has to be closed by the task that opened it."""
        from mcp import Client, StdioServerParameters, stdio_client
        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

        try:
            async with AsyncExitStack() as stack:
                transport: Any
                if address:
                    web = await stack.enter_async_context(create_mcp_http_client(headers=dict(headers or {})))
                    transport = streamable_http_client(address, http_client=web)
                else:
                    first, *rest = command
                    # A file, and not this program's own output: a notebook's is none that another program can write to.
                    printed: Any = self._printed
                    transport = stdio_client(StdioServerParameters(command=first, args=rest, env=dict(env or {})), errlog=printed)
                client = await stack.enter_async_context(Client(transport, read_timeout_seconds=self._timeout))
                tools, more = [], None
                while True:
                    page = await client.list_tools(cursor=more)
                    tools += page.tools
                    if not (more := page.next_cursor):
                        break
                self._client = client
                opened.set_result(tools)
                await self._closing.wait()
        except BaseException as e:
            if not opened.done():
                why = _first(e)
                opened.set_exception(why if isinstance(why, OSError) else ConnectionError(f"{type(why).__name__}: {why}"))
            if isinstance(e, asyncio.CancelledError):
                raise

    async def _answer(self, name: str, arguments: dict[str, Any]) -> str:
        """What the tool ``name`` answers. From any loop: the server's own does the asking, and a cancelled caller cancels it there."""
        with self._lock:
            if self._closed:
                raise RuntimeError(f"{self!r} is closed: its tools work until the end of its with block")
            asked = asyncio.run_coroutine_threadsafe(self._ask(name, arguments), self._loop)
        return await asyncio.wrap_future(asked)

    async def _ask(self, name: str, arguments: dict[str, Any]) -> str:
        from mcp import MCPError

        assert self._client is not None
        try:
            result = await self._client.call_tool(name, arguments, read_timeout_seconds=self._timeout)
        except MCPError as e:
            if e.code == _TIMED_OUT:
                raise TimeoutError(f"{name} did not answer in {self._timeout:g} seconds") from None
            if e.code != _CLOSED:
                raise
            stopped = ConnectionError(f"the MCP server of {name} has stopped")
            if printed := self._said():
                stopped.add_note(f"It printed:\n{printed}")        # for the program's traceback, and not for the model
            raise stopped from None
        text = _text(result)
        if result.is_error:
            raise RuntimeError(text or f"{name} failed, and didn't say why")
        return text

    def _said(self) -> str:
        """The end of what the server printed."""
        if self._printed.closed:
            return ""
        # To its end, where the server goes on writing: the two share the place.
        self._printed.seek(0)
        lines = self._printed.read().decode("utf-8", "replace").strip().splitlines()
        return "\n".join(lines[-20:])

    def _failed(self, why: str) -> str:
        said = f"the MCP server {self._what!r}: {why}"
        printed = self._said()
        return f"{said}. It printed:\n{printed}" if printed else said

    def close(self) -> None:
        """Ends the connection, and the server where a command started it. Its tools can't be used any more."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        atexit.unregister(self.close)
        self._loop.call_soon_threadsafe(self._closing.set)
        try:
            # A server that runs has a moment to finish before it is made to.
            self._held.result(0.1 if self._client is None else 10)
        except Exception:
            self._held.cancel()
            concurrent.futures.wait([self._held], 10)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(10)
            if not self._thread.is_alive():
                self._loop.close()
            self._printed.close()

    def __getitem__(self, name: str) -> Callable[..., str]:
        for tool in self.tools:
            if tool.__name__ == name:
                return tool
        raise KeyError(f"{name}: there is no such tool. There are: {', '.join(t.__name__ for t in self.tools)}")

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<MCP server {self._what!r}, {len(self.tools)} tools{', closed' if self._closed else ''}>"


def _words(server: str | Sequence[str]) -> list[str]:
    """A command as its words, the first of them a program that is there."""
    if isinstance(server, str):
        # Windows has backslashes in its paths, which are no escapes.
        words = [w.strip("\"'") for w in shlex.split(server, posix=False)] if os.name == "nt" else shlex.split(server)
    else:
        words = [os.fspath(w) for w in server]
    if not words:
        raise ValueError("an MCP server is a command that starts it, or an address that begins with https://")
    if words[0] in ("python", "python3") and sys.executable:
        words[0] = sys.executable
    if shutil.which(words[0]) is None:
        raise FileNotFoundError(f"there is no program {words[0]!r} to start the MCP server with")
    return words


def _name(name: str) -> str:
    """A tool's name with the letters a model may write in one."""
    return re.sub(r"\W", "_", name, flags=re.ASCII)


def _first(error: BaseException) -> BaseException:
    """The first of what went wrong: tasks that fail together come in groups."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


def _text(result: Any) -> str:
    """An answer as the text the model is told."""
    parts = []
    for part in result.content:
        if part.type == "text":
            parts.append(part.text)
        elif part.type == "resource" and hasattr(part.resource, "text"):
            parts.append(part.resource.text)
        elif part.type == "resource_link":
            parts.append(str(part.uri))
        else:
            parts.append(f"({part.type}, which can't be given to the model)")
    if not parts and result.structured_content is not None:
        return json.dumps(result.structured_content, ensure_ascii=False)
    return "\n".join(parts)
