"""The other commands: a server, embeddings and reranking."""

from __future__ import annotations

from typing import Any, overload

import tenslib

from tensrun._models import Name, open_model


def serve(
    model: Name, host: str = "127.0.0.1", port: int = 8080, *, api_key: str | None = None, chat_page: bool = True,
    download: bool = True, **options: Any,
) -> tenslib.Server:
    """Serves a model to other programs with OpenAI's API, and returns at once with the running server: ``server.url`` is its
    address, ``server.wait()`` waits until Ctrl-C, ``server.close()`` (or the end of a ``with`` block) stops it.

    ``model``, ``download`` and ``options`` are ``load``'s; the rest is ``tenslib.Model.serve``'s. It serves that one model."""
    return open_model("chat", model, download, options).serve(host, port, api_key=api_key, chat_page=chat_page)


@overload
def embed(model: Name, text: str, *, download: bool = True, **options: Any) -> list[float]: ...


@overload
def embed(model: Name, text: list[str], *, download: bool = True, **options: Any) -> list[list[float]]: ...


def embed(
    model: Name, text: str | list[str], *, download: bool = True, **options: Any
) -> list[float] | list[list[float]]:
    """The embedding of a text, or of each text of a list, by a model that makes them: numbers that are close where meanings
    are."""
    found = open_model("embed", model, download, options).embed([text] if isinstance(text, str) else list(text))
    return found[0] if isinstance(text, str) else found


def rerank(
    model: Name, query: str, documents: list[str], *, top_n: int | None = None, download: bool = True, **options: Any
) -> list[dict[str, Any]]:
    """The documents by how well they answer ``query``, the best first, by a model made for it: each
    ``{"index", "relevance_score"}``, ``index`` being its place in ``documents``. ``top_n``: how many to give."""
    return open_model("rerank", model, download, options).rerank(query, documents, top_n=top_n)
