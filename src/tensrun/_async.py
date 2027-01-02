"""The same conversation for an ``async`` program: a message's steps, each taken on a thread of its own while the program goes on, and
``async`` functions among its tools.

A message is one generator (``Chat._answer``), which waits for the model and calls the tools. ``say`` runs it where it is called. Here
each step of it is asked for when the program asks, so that leaving at a call means the call is not made, as in ``steps``. What the
generator has to ask of the program it is in goes through its ``Waiter``: to wait for an ``async`` tool, and whether to stop."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import inspect
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Generic, TypeVar, cast

import tenslib

T = TypeVar("T")
_END: Any = object()


class Stopped(BaseException):
    """The program has given the message up (its task was cancelled). Not an ``Exception``: it is no failure of a tool's."""


class Waiter:
    """How a message waits, in a program that is not ``async``."""

    def check(self) -> None:
        """Raises ``Stopped`` if the message was given up."""

    def watch(self, stream: tenslib.Stream) -> None:
        """The reply the model is writing now, to be closed if the message is given up."""

    def wait(self, value: Awaitable[T]) -> T:
        """What an ``async`` function returns, run to its end on an event loop of its own."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_awaited(value))
        # A notebook's cell, or a program that calls `say` from a coroutine: this thread's loop is taken.
        with ThreadPoolExecutor(1, "tensrun") as other:
            return other.submit(contextvars.copy_context().run, asyncio.run, _awaited(value)).result()


class AsyncWaiter(Waiter):
    """How a message waits in an ``async`` program: its tools' coroutines run on the program's loop, as the program's own do."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        # Opening the model (and downloading it) can't be stopped, and nothing has been said yet: it is not waited for.
        self.opening = False
        self._stopped = False
        self._lock = threading.Lock()
        self._stream: tenslib.Stream | None = None
        self._tool: concurrent.futures.Future[Any] | None = None

    def check(self) -> None:
        if self._stopped:
            raise Stopped

    def watch(self, stream: tenslib.Stream) -> None:
        with self._lock:
            self._stream = stream
        if self._stopped:
            stream.close()

    def wait(self, value: Awaitable[T]) -> T:
        assert self.loop is not None
        with self._lock:
            tool = self._tool = asyncio.run_coroutine_threadsafe(_awaited(value), self.loop)
        if self._stopped:
            tool.cancel()
        try:
            return tool.result()
        except concurrent.futures.CancelledError:
            self.check()
            raise       # the tool cancelled itself, which is its error

    def stop(self) -> None:
        """Gives the message up: the model stops writing, and an ``async`` tool is cancelled. From any thread."""
        self._stopped = True
        with self._lock:
            stream, tool = self._stream, self._tool
        if stream is not None:
            stream.close()
        if tool is not None:
            tool.cancel()


async def _awaited(value: Awaitable[T]) -> T:
    return await value


def settled(value: Any, waiter: Waiter) -> Any:
    """What a function of the program's returned, waited for if it is an ``async`` one's."""
    return waiter.wait(value) if inspect.isawaitable(value) else value


class Turns:
    """Whose turn it is in a chat: one message at a time, since each goes on from the last."""

    def __init__(self) -> None:
        self.now: _Message | None = None

    async def take(self, message: _Message) -> None:
        while (other := self.now) is not None:
            if other.left_behind():
                await other.close()
            else:
                await other.over()
        self.now = message


class Asked(AsyncIterator[T], Generic[T]):
    """A message's steps, or the pieces of its answer, for ``async for``. Leaving the loop leaves the message, as with ``steps``; a task
    that is cancelled gives it up, as an error does."""

    # Only the program holds this, so that it is known when nobody does any more. The chat holds the message.
    def __init__(self, steps: Generator[T, None, None], waiter: AsyncWaiter, turns: Turns | None = None) -> None:
        self._message = _Message(steps, waiter, turns)

    def __aiter__(self) -> Asked[T]:
        return self

    async def __anext__(self) -> T:
        step = await self._message.step()
        if step is _END:
            raise StopAsyncIteration
        return cast(T, step)

    async def aclose(self) -> None:
        """Leaves the message where it is. Nobody has to call this: a loop that is left does."""
        await self._message.close()

    def __del__(self) -> None:
        self._message.leave()


class _Message:
    """A message under way: its generator, and the thread the generator's steps are taken on."""

    def __init__(self, steps: Generator[Any, None, None], waiter: AsyncWaiter, turns: Turns | None) -> None:
        self._steps = steps
        self._waiter = waiter
        self._turns = turns
        self._thread: ThreadPoolExecutor | None = None      # once it has begun
        self._context = contextvars.copy_context()
        self._task: asyncio.Task[Any] | None = None         # the one that asked for the last step
        self._busy = self._over = False
        self._waiting: list[asyncio.Future[None]] = []

    async def step(self) -> Any:
        """The next step, or ``_END``."""
        if self._over:
            return _END
        if self._busy:
            raise RuntimeError("this answer is being waited for already")
        self._busy = True
        try:
            if self._thread is None:
                if self._turns is not None:
                    await self._turns.take(self)
                self._waiter.loop = asyncio.get_running_loop()
                self._thread = ThreadPoolExecutor(1, "tensrun")
            self._task = asyncio.current_task()
            step = await self._on_thread(next, self._steps, _END)
        except BaseException:
            self._end()
            raise
        finally:
            self._busy = False
        if step is _END:
            self._end()
        return step

    async def close(self) -> None:
        """Leaves it where it is."""
        if self._over:
            return
        if self._busy:
            raise RuntimeError("this answer is being waited for: cancel the task that waits")
        self._busy = True
        try:
            if self._thread is not None:
                await self._on_thread(self._steps.close)
        finally:
            self._busy = False
            self._end()

    def leave(self) -> None:
        """``close`` without waiting for it, from wherever Python finds that nobody holds the answer."""
        if self._over or self._busy or self._thread is None:
            return
        self._busy = True
        try:
            # The next message's turn comes once this one is remembered.
            self._thread.submit(self._steps.close).add_done_callback(lambda _: self._end())
        except RuntimeError:        # Python is ending, and takes no more work
            self._over = True

    def left_behind(self) -> bool:
        """Whether nobody will ask for more: the task that did has ended, or is asking something else now."""
        return not self._busy and self._task is not None and (self._task.done() or self._task is asyncio.current_task())

    async def over(self) -> None:
        """Waits for its end."""
        if not self._over:
            waiting = asyncio.get_running_loop().create_future()
            self._waiting.append(waiting)
            await waiting

    def _end(self) -> None:
        if self._over:
            return
        self._over = True
        if self._thread is not None:
            self._thread.shutdown(wait=False)
        if self._turns is not None and self._turns.now is self:
            self._turns.now = None
        for waiting in self._waiting:
            if not (loop := waiting.get_loop()).is_closed():
                loop.call_soon_threadsafe(_wake, waiting)

    async def _on_thread(self, do: Callable[..., Any], *given: Any) -> Any:
        """``do`` on the message's thread. Cancelled meanwhile, it is stopped, and waited for until it has: a tenth of a second for the
        model, and as long as it takes for a tool that is a plain function."""
        assert self._thread is not None
        doing = asyncio.wrap_future(self._thread.submit(self._context.run, do, *given))
        try:
            await asyncio.wait([doing])
        except asyncio.CancelledError:
            self._waiter.stop()
            if self._waiter.opening:
                doing.add_done_callback(_looked_at)
                raise
            await _through(doing)
            if not _looked_at(doing) and doing.result() is not _END:
                # It had just taken a step: it is told where it stands now.
                given_up = asyncio.wrap_future(self._thread.submit(self._context.run, lambda: self._steps.throw(Stopped())))
                await _through(given_up)
                _looked_at(given_up)
            raise
        return doing.result()


def _wake(waiting: asyncio.Future[None]) -> None:
    if not waiting.done():
        waiting.set_result(None)


def _looked_at(done: asyncio.Future[Any]) -> bool:
    """Whether it failed. (asyncio prints an error that nobody looks at.)"""
    return done.cancelled() or done.exception() is not None


async def _through(doing: asyncio.Future[Any]) -> None:
    """Waits for the end of ``doing``, whatever happens to this task meanwhile."""
    while not doing.done():
        try:
            await asyncio.wait([doing])
        except asyncio.CancelledError:
            pass
