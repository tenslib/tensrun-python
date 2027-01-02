"""Names to models: finding them on this machine (tenstag), downloading them, and keeping the open ones (tenslib)."""

from __future__ import annotations

import difflib
import inspect
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tenslib
import tenstag

Progress = Callable[[str, str, "int | None", "int | None"], None]


class ModelNotFound(LookupError):
    """No model on this machine has the name, or several have: ``candidates`` are then their names."""

    def __init__(self, message: str, candidates: list[str] | None = None) -> None:
        super().__init__(message)
        self.candidates = candidates or []


@dataclass(frozen=True)
class Installed:
    """A model on this machine: ``name`` is what to call it by, ``path`` the file or folder, ``size`` its bytes, ``quant``
    the number format in its name (``"Q4_K_M"``), empty where it has none."""

    name: str
    path: Path
    size: int
    quant: str = ""

    def __str__(self) -> str:
        return self.name


Name = str | os.PathLike[str] | Installed | tenslib.Model
"""What the functions take for a model: a name or a path (``load`` says which names), one of ``models()``, or an open one."""


def _is_a_model(entry: tenstag.Entry) -> bool:
    """Whether tenslib might open it: a GGUF file or a Hugging Face folder, and not a projector (a model's eyes, in a file of
    its own) or an importance matrix (what a model was measured by, to make smaller files of it), so that a name means the model."""
    if entry.format not in (tenstag.Format.GGUF, tenstag.Format.HF_DIRECTORY):
        return False
    name = entry.path.name.lower()
    # Some models have "imatrix" in their names as well, for being made with one: those have a number format there too. (tenstag may take
    # the word for the format.)
    matrix = "imatrix" in name and entry.quant.lower() in ("", "imatrix")
    return "mmproj" not in name and not matrix


def _library() -> tenstag.Library:
    library = tenstag.Library.open()
    library.only(_is_a_model)
    return library


def models(search: str = "") -> list[Installed]:
    """The models on this machine, wherever the programs that downloaded them keep them (the Hugging Face cache, LM Studio,
    Ollama and others); with ``search``, those whose name holds every word of it."""
    return [Installed(e.id, e.path, e.bytes, e.quant) for e in _library().search(search)]


def find(name: str | os.PathLike[str] | Installed, download: bool = True) -> Path:
    """The file or folder ``name`` means (see ``load``), downloaded if it is a Hugging Face name that is not here, unless
    ``download`` says not to."""
    if isinstance(name, Installed):
        return name.path
    text = os.fspath(name)
    library = _library()
    try:
        entry = library.resolve(text)
    except tenstag.Ambiguous as e:
        # When a repository changes, the version from before stays in the cache beside the new one, as org/name:Q4_K_M@<commit>.
        # Where those are all there is to choose from, the current one is meant.
        current = {c.partition("@")[0] for c in e.candidates}
        if len(current) != 1 or not current.issubset(e.candidates):
            raise ModelNotFound(str(e), e.candidates) from None
        entry = library.resolve(current.pop())
    except tenstag.NotFound as e:
        target = library.locations.names.get(text, text)
        if tenstag.HubRef.parse(target) is None:
            raise ModelNotFound(f"{e}. tensrun.models() lists those on this machine") from None
        if not download:
            raise ModelNotFound(
                f"{text} is not on this machine, and download=False was given: tensrun.pull({text!r}) fetches it"
            ) from None
        return pull(target)
    if entry.parts:
        raise ModelNotFound(f"{entry.id}: its store keeps it in parts without their names, which can't be opened from Python yet")
    return entry.path


def _size(count: int) -> str:
    return f"{count / 1e9:.1f} GB" if count >= 1e9 else f"{count / 1e6:.1f} MB"


class _Shown:
    """A download as the person sees it, on the standard error stream: a line for each file as it begins, with its size, which a
    terminal then writes over with how far it has got. (A notebook or a log gets the line alone.)"""

    def __init__(self) -> None:
        self.file = ""
        self.last = 0.0
        self.live = sys.stderr.isatty()

    def __call__(self, event: str, file: str, done: int | None, total: int | None) -> None:
        # The small files beside a model (its settings, its page) are not worth a line.
        if event != "receiving" or (total is not None and total < 5_000_000):
            return
        if file != self.file:
            self.end()
            self.file = file
            sys.stderr.write(f"Downloading {file}" + (f" ({_size(total)})" if total else "") + ("" if self.live else "\n"))
        elif self.live and done is not None and time.monotonic() - self.last >= 0.2:
            sys.stderr.write(f"\rDownloading {file}: {_size(done)}" + (f" of {_size(total)}" if total else "") + "   ")
            self.last = time.monotonic()
        sys.stderr.flush()

    def end(self) -> None:
        if self.file and self.live:
            sys.stderr.write("\n")
        self.file = ""


def pull(name: str, *, progress: Progress | None = None) -> Path:
    """Downloads a model by its Hugging Face name (``org/name``, ``org/name:Q4_K_M``) into the Hugging Face cache, or brings
    the copy there up to date, and returns its path. It says what it downloads and how large it is; ``progress`` takes that over
    (``tenslib.pull`` says how it is called)."""
    if progress is not None:
        return tenslib.pull(name, progress=progress)
    shown = _Shown()
    try:
        return tenslib.pull(name, progress=shown)
    finally:
        shown.end()


# The options of tenslib.Model, by which a call's settings are told from the request's. `thinking` is not among them: a request
# says it for itself, so that changing it does not open the model again. The path and the id are `load`'s to give.
OPTIONS = frozenset(inspect.signature(tenslib.Model.__init__).parameters) - {"self", "path", "id", "thinking"}


@dataclass
class _Open:
    path: Path
    options: dict[str, Any]
    model: tenslib.Model
    version: list[tuple[str, int, int]]


# The models kept open, one for each use: writing ("chat"), "embed" and "rerank", so that a program that searches with one model and
# answers with another does not load them again at every turn.
_open: dict[str, _Open] = {}
_lock = threading.RLock()


def _version(path: Path) -> list[tuple[str, int, int]]:
    """What tells a model's files from those that were at its path before: a program that makes models writes one name over and over."""
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    return [(f.name, s.st_size, s.st_mtime_ns) for f in files for s in [f.stat()]]


def unknown(names: Iterable[str], known: Iterable[str], what: str) -> TypeError:
    """The error for settings that are none, with what each was perhaps meant to be: a misspelt one must not do nothing."""
    said = []
    for name in sorted(names):
        near = difflib.get_close_matches(name, known, 1)
        said.append(f"{name} (did you mean {near[0]}?)" if near else name)
    return TypeError(f"{', '.join(said)}: not {what}")


def load(name: Name, *, download: bool = True, **options: Any) -> tenslib.Model:
    """The model ``name`` means, open and ready: a ``tenslib.Model``, with everything that can do.

    ``name`` is a path to a GGUF file or a Hugging Face folder, a Hugging Face name (``org/name:Q4_K_M``), the name of a
    model ``models()`` lists, or a few words that only one of them holds (``"qwen3 0.6"``). A Hugging Face name that is not on
    this machine is downloaded first (once), unless ``download=False``; words never download anything. ``options`` are ``tenslib.Model``'s, by its names or the program
    tensrun's (``device``, ``mode``, ``ctx``, ``gpu_memory``, ``projector``, ``draft``, ...); the two that are files, ``projector``
    and ``draft``, may be given by name as well.

    A model stays open for the next call that names it, until another takes its place or ``unload``. A call without options
    takes it as it is; one with other options opens it again with those."""
    return open_model("chat", name, download, options)


def open_model(
    use: str, name: Name, download: bool, options: dict[str, Any], see: bool = False
) -> tenslib.Model:
    """``load`` for a ``use``. With ``see``, the model must be able to take pictures: its own projector is opened with it, beside
    the options it already has."""
    if isinstance(name, tenslib.Model):
        if options:
            raise TypeError(f"{', '.join(sorted(options))}: options of a model that is still to be opened, and this one is open")
        return name
    if not OPTIONS.issuperset(options):
        raise unknown(set(options) - OPTIONS, OPTIONS, f"an option of a model (those are {', '.join(sorted(OPTIONS))})")
    with _lock:
        path = find(name, download)
        version = _version(path)
        options = {k: _file(v, download) if k in ("projector", "mmproj", "draft") else v for k, v in options.items()}
        if options.get("projector") is True or options.get("mmproj") is True:
            options.pop("mmproj", None)
            options["projector"] = _projector(path, download)
        sees = options.get("projector") or options.get("mmproj")
        one: _Open | None = None
        for one in _open.values():
            if one.path != path or one.version != version or any(one.options.get(k) != v for k, v in options.items()):
                continue
            if not see or one.options.get("projector") or one.options.get("mmproj"):
                return one.model
            options = dict(one.options)
        if see and not sees:
            options = {**options, "projector": _projector(path, download)}
        # The one it takes the place of goes first, so that its memory is free for this one; so does the same model with other
        # options, whatever it was open for.
        one = None
        for other in [u for u, o in _open.items() if u == use or o.path == path]:
            del _open[other]
        model = tenslib.Model(path, **options)
        _open[use] = _Open(path, dict(options), model, version)
        return model


def _file(given: Any, download: bool) -> Any:
    """An option that is a model's file, given by name, as its path; anything else as it is (``projector=True``, a path)."""
    if not isinstance(given, str) or os.path.exists(given):
        return given
    if tenstag.HubRef.parse(given) is None or not given.lower().endswith(".gguf"):
        return find(given, download)
    # A file named in full (org/name:mmproj-F16.gguf), which may be a projector, and those are no models to `find`.
    try:
        return tenstag.Library.open().resolve(given).path
    except tenstag.NotFound:
        if not download:
            raise ModelNotFound(f"{given} is not on this machine, and download=False was given") from None
    return pull(given)


# A model's folder in the Hugging Face cache: models--org--name/snapshots/<commit>.
_SNAPSHOT = re.compile(r"models--([^/\\]+?)--([^/\\]+)[/\\]snapshots[/\\]([0-9a-f]{40})")


def _best_projector(names: Iterable[str]) -> str | None:
    """The projector among files' names: of several, the one in 16 bits, as they are published in more than one format."""
    found = sorted(n for n in names if "mmproj" in n.lower() and n.lower().endswith(".gguf"))
    return next((n for form in ("bf16", "f16", "") for n in found if form in n.lower()), None)


def _projector(path: Path, download: bool) -> Path:
    """The projector of the model at ``path`` (what lets it see pictures): the folder itself, the file beside a GGUF file, or the
    one its Hugging Face repository has, downloaded."""
    if path.is_dir():
        return path
    beside = _best_projector(f.name for f in path.parent.glob("*.gguf"))
    if beside is not None:
        return path.parent / beside
    from_hub = _SNAPSHOT.search(str(path))
    if from_hub and download and os.environ.get("HF_HUB_OFFLINE", "").lower() not in ("1", "true", "yes", "on"):
        org, name, commit = from_hub.groups()
        published = _best_projector(_published(f"{org}/{name}", commit))
        if published is not None:
            return _file(f"{org}/{name}:{published}@{commit}", True)
    raise FileNotFoundError(
        f"{path.name} cannot see pictures by itself, and there is no projector file (mmproj-....gguf) with it. If another repository has "
        'the one for this model, give it: projector="org/name:mmproj-....gguf"'
    )


def _published(repo: str, commit: str) -> list[str]:
    """The names of a Hugging Face repository's files; none where it cannot be asked."""
    hub = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    asked = urllib.request.Request(f"{hub}/api/models/{repo}/revision/{commit}", headers={"User-Agent": "tensrun-python"})
    try:
        with urllib.request.urlopen(asked, timeout=20) as answer:
            return [f["rfilename"] for f in json.load(answer).get("siblings", [])]
    except (OSError, ValueError):
        return []


def unload() -> None:
    """Closes the models kept open, and frees their memory. (One that the program itself still holds, from ``load`` or in a
    ``Chat`` or a server, stays until that is gone too.)"""
    with _lock:
        _open.clear()
