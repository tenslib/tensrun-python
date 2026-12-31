"""A machine with nothing on it but two tiny models, in a Hugging Face cache of the tests' own."""

import pytest
from tiny_model import tiny_model_bytes

import tensrun

COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny") / "tiny.gguf"
    path.write_bytes(tiny_model_bytes())
    return path


@pytest.fixture(autouse=True)
def machine(tmp_path, tiny, monkeypatch):
    """The Hugging Face cache as huggingface_hub writes it, with two repositories, one of them with a projector beside its model.
    The home folder is the test's too, so that nothing of the person's is looked at."""
    for name in ("HF_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "TENSTAG_PATH", "LLAMA_CACHE", "OLLAMA_MODELS"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("TENSTAG_CACHE_DIR", str(tmp_path / "tenstag"))
    monkeypatch.setenv("TENSTAG_CONFIG", str(tmp_path / "config.toml"))
    (tmp_path / "config.toml").write_text(f"defaults = false\n\n[[location]]\npath = '{tmp_path / 'hub'}'\n\n[names]\nsmall = 'test/apple:F32'\n")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for repo, files in (("apple", ["apple-F32.gguf"]), ("pear", ["pear-F32.gguf", "mmproj-pear-F16.gguf"])):
        folder = tmp_path / "hub" / f"models--test--{repo}"
        (folder / "refs").mkdir(parents=True)
        (folder / "refs" / "main").write_text(COMMIT)
        snapshot = folder / "snapshots" / COMMIT
        snapshot.mkdir(parents=True)
        for file in files:
            (snapshot / file).write_bytes(tiny.read_bytes())
    yield
    tensrun.unload()
