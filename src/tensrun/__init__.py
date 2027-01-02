"""tensrun for Python: run LLM models locally.

>>> import tensrun
>>> print(tensrun.run("qwen3 0.6", "Why is the sky blue?"))
>>> chat = tensrun.chat("qwen3 0.6")
>>> print(chat.say("My name is Sam."))
>>> print(chat.say("What's my name?"))

The functions are named after the commands of the program tensrun, and take a model as it does: a file, a Hugging Face name, or a
few words of the name of a model that is already on the machine. The work is done by the package ``tenslib``, in this
process, and the models are its own: ``load`` gives the ``tenslib.Model`` behind a name, and every function here also takes
one, so the two are used together without loading anything twice.
"""

from importlib.metadata import PackageNotFoundError, version

from tenslib import Device, RequestError, TenslibError, devices

from tensrun._chat import Chat, arun, chat, run
from tensrun._extract import extract
from tensrun._mcp import mcp
from tensrun._models import Installed, ModelNotFound, load, models, pull, unload
from tensrun._others import embed, rerank, serve
from tensrun._tools import ToolCall, ToolResult, TooManyRounds

try:
    __version__ = version("tensrun")
except PackageNotFoundError:  # run from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = [
    "run", "arun", "chat", "Chat", "extract", "mcp", "serve", "embed", "rerank", "models", "Installed", "pull", "load", "unload", "devices", "Device", "ModelNotFound", "RequestError", "TenslibError",
    "ToolCall", "ToolResult", "TooManyRounds",
    "__version__",
]
