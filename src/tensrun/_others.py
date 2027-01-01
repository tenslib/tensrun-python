"""The other commands: a server, embeddings and reranking."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, overload

import tenslib

from tensrun._models import Name, open_model

if TYPE_CHECKING:  # it is not needed to run: only who asks for arrays has it
    from numpy import float32
    from numpy.typing import NDArray


def serve(
    model: Name, host: str = "127.0.0.1", port: int = 8080, *, api_key: str | None = None, chat_page: bool = True,
    download: bool = True, **options: Any,
) -> tenslib.Server:
    """Serves a model to other programs with OpenAI's API, and returns at once with the running server: ``server.url`` is its
    address, ``server.wait()`` waits until Ctrl-C, ``server.close()`` (or the end of a ``with`` block) stops it.

    ``model``, ``download`` and ``options`` are ``load``'s; the rest is ``tenslib.Model.serve``'s. It serves that one model."""
    return open_model("chat", model, download, options).serve(host, port, api_key=api_key, chat_page=chat_page)


@overload
def embed(model: Name, text: str, *, numpy: Literal[False] = False, download: bool = True, **options: Any) -> list[float]: ...


@overload
def embed(model: Name, text: list[str], *, numpy: Literal[False] = False, download: bool = True, **options: Any) -> list[list[float]]: ...


@overload
def embed(model: Name, text: str | list[str], *, numpy: Literal[True], download: bool = True, **options: Any) -> NDArray[float32]: ...


def embed(
    model: Name, text: str | list[str], *, numpy: bool = False, download: bool = True, **options: Any
) -> list[float] | list[list[float]] | NDArray[float32]:
    """The embedding of a text, or of each text of a list, by a model that makes them: numbers that are close where meanings
    are.

    With ``numpy=True``, as a NumPy array: of a list, with a row for each text. That is much quicker to search where there are many
    (``vectors @ asked`` compares a question with all of them), and NumPy must be installed for it."""
    texts = [text] if isinstance(text, str) else list(text)
    opened = open_model("embed", model, download, options)
    found = opened.embed(texts, numpy=True) if numpy else opened.embed(texts)
    return found[0] if isinstance(text, str) else found


def rerank(
    model: Name, query: str, documents: list[str], *, top_n: int | None = None, download: bool = True, **options: Any
) -> list[dict[str, Any]]:
    """The documents by how well they answer ``query``, the best first, by a model made for it: each
    ``{"index", "relevance_score"}``, ``index`` being its place in ``documents``. ``top_n``: how many to give."""
    return open_model("rerank", model, download, options).rerank(query, documents, top_n=top_n)
