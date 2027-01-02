import json
import os
import urllib.request
import weakref

import pytest
import tenslib
from tiny_model import tiny_model_bytes

import tensrun
from tensrun import _models

# On the CPU, so that the tests are the same everywhere; letters alone, so that a reply never ends of itself.
CPU = {"device": "cpu"}
LETTERS = {"max_tokens": 6, "temp": 0, "grammar": "root ::= [a-z] root"}


def test_models_are_listed_and_searched():
    found = tensrun.models()
    assert [m.name for m in found] == [str(m) for m in found] and len(found) == 2
    (pear,) = tensrun.models("pear f32")
    assert "pear" in pear.name and pear.path.name == "pear-F32.gguf" and pear.size == pear.path.stat().st_size
    assert tensrun.models("plum") == []


def test_a_name_means_a_model(tiny):
    apple = _models.find("test/apple:F32")
    assert apple.name == "apple-F32.gguf"
    for name in ("apple", "small", "test/apple", tensrun.models("apple")[0].name):
        assert _models.find(name) == apple
    assert _models.find(tiny) == tiny
    # Its projector is not a model.
    assert _models.find("pear").name == "pear-F32.gguf"
    # And so does one of the list.
    (listed,) = tensrun.models("apple")
    assert _models.find(listed) == apple and len(tensrun.run(listed, "Hi", **CPU, **LETTERS)) == 6


def test_a_name_that_means_none_or_several_is_said():
    with pytest.raises(tensrun.ModelNotFound, match="models()") as none:
        tensrun.run("plum", "Hi")
    assert none.value.candidates == [] and isinstance(none.value, LookupError)
    with pytest.raises(tensrun.ModelNotFound) as several:
        tensrun.run("f32", "Hi")
    assert len(several.value.candidates) == 2


def test_importance_matrices_are_no_models(tiny, tmp_path):
    (snapshot,) = (tmp_path / "hub" / "models--test--apple" / "snapshots").iterdir()
    for name in ("apple.imatrix.gguf", "apple-imatrix.gguf", "imatrix.gguf", "apple-imatrix-Q4_K_M.gguf"):
        (snapshot / name).write_bytes(tiny.read_bytes())
    assert sorted(m.path.name for m in tensrun.models("apple")) == ["apple-F32.gguf", "apple-imatrix-Q4_K_M.gguf"]
    assert _models.find("test/apple:F32").name == "apple-F32.gguf"


def test_an_older_version_in_the_cache_is_passed_over(tiny, tmp_path):
    folder = tmp_path / "hub" / "models--test--apple"
    now = (folder / "refs" / "main").read_text()
    for old in ("a" * 40, "b" * 40):
        (folder / "snapshots" / old).mkdir()
        (folder / "snapshots" / old / "apple-F32.gguf").write_bytes(tiny.read_bytes())
    assert len(tensrun.models("apple")) == 3
    for name in ("apple", "test/apple", "test/apple:F32"):
        assert tensrun._models.find(name).parent.name == now
    # An older one is still there for who asks for it, and two models are still two.
    assert tensrun._models.find("test/apple:F32@" + "a" * 40).parent.name == "a" * 40
    with pytest.raises(tensrun.ModelNotFound) as several:
        tensrun._models.find("test")
    assert len(several.value.candidates) == 4


def test_only_a_hugging_face_name_is_downloaded_and_once(monkeypatch, tiny):
    asked = []
    monkeypatch.setattr(tenslib, "pull", lambda name, progress=None: asked.append(name) or tiny)
    with pytest.raises(tensrun.ModelNotFound, match="download=False"):
        tensrun.run("someone/else:Q4_K_M", "Hi", download=False)
    with pytest.raises(tensrun.ModelNotFound):
        tensrun.run("some other words", "Hi")
    # One that is here is not asked for again.
    tensrun.run("test/apple:F32", "Hi", **CPU, **LETTERS)
    assert asked == []
    assert len(tensrun.run("someone/else:Q4_K_M", "Hi", **CPU, **LETTERS)) == 6
    assert asked == ["someone/else:Q4_K_M"]


def test_a_download_says_what_and_how_large(monkeypatch, tiny, capsys):
    def pulled(name, progress):
        for file, total in (("a.gguf", 2_500_000_000), ("config.json", 2_000), ("b.gguf", 12_000_000)):
            for done in (0, total // 2, total):
                progress("receiving", file, done, total)
            progress("received", file, None, None)
        return tiny

    monkeypatch.setattr(tenslib, "pull", pulled)
    tensrun.pull("someone/else")
    assert capsys.readouterr().err == "Downloading a.gguf (2.5 GB)\nDownloading b.gguf (12.0 MB)\n"
    monkeypatch.setattr("sys.stderr.isatty", lambda: True)
    tensrun.pull("someone/else")
    shown = capsys.readouterr().err
    assert shown.startswith("Downloading a.gguf (2.5 GB)\rDownloading a.gguf: 1.2 GB of 2.5 GB") and shown.count("\n") == 2


def test_run_answers_whole_and_in_pieces():
    whole = tensrun.run("apple", "Hi", system="Be brief.", **CPU, **LETTERS)
    assert isinstance(whole, str) and len(whole) == 6
    pieces = tensrun.run("apple", "Hi", system="Be brief.", stream=True, **LETTERS)
    assert "".join(pieces) == whole


def test_a_chat_remembers():
    chat = tensrun.chat("apple", system="Be brief.", **CPU, **LETTERS)
    first = chat.say("One")
    second = "".join(chat.say("Two", stream=True, max_tokens=4))
    assert len(first) == 6 and len(second) == 4
    assert [m["role"] for m in chat.messages] == ["system", "user", "assistant", "user", "assistant"]
    assert [m["content"] for m in chat.messages] == ["Be brief.", "One", first, "Two", second]
    assert isinstance(chat.reply, tenslib.Reply) and chat.reply.usage["completion_tokens"] == 4
    chat.reset()
    assert [m["role"] for m in chat.messages] == ["system"] and chat.reply is None
    assert chat.say("One") == first


def test_a_reply_left_early_is_remembered_as_far_as_it_went():
    chat = tensrun.chat("apple", **CPU, **{**LETTERS, "max_tokens": 500})
    for piece in chat.say("One", stream=True):
        break
    assert [m["content"] for m in chat.messages] == ["One", piece]


def test_a_message_that_fails_is_not_remembered():
    chat = tensrun.chat("apple", **CPU, **LETTERS)
    with pytest.raises(tenslib.RequestError):
        chat.say("One", response_format={"type": "nonsense"})
    assert chat.messages == []


def test_a_model_stays_open_and_is_a_tenslib_model():
    model = tensrun.load("apple", ctx=128, **CPU)
    assert isinstance(model, tenslib.Model) and model.info["context"] == 128
    # The same one: by another of its names, for another use, and with an option it already has.
    assert tensrun.load("test/apple:F32") is model and tensrun.chat("small").model is model
    assert tensrun.load("apple", ctx=128) is model
    # What takes a name takes the model itself, a tenslib.Model of the program's own among them.
    assert tensrun.chat(model).model is model
    assert tensrun.run(model, "Hi", **LETTERS) == tensrun.run("apple", "Hi", **LETTERS)
    with pytest.raises(TypeError, match="open"):
        tensrun.run(model, "Hi", ctx=64)


def test_another_model_or_other_options_take_its_place():
    first = tensrun.load("apple", **CPU)
    second = tensrun.load("apple", ctx=64, **CPU)
    assert second is not first and tensrun.load("apple") is second
    gone = weakref.ref(second)
    # Its memory is free before the next is opened, not after.
    opened = tenslib.Model.__init__
    seen = []

    def watched(self, *args, **options):
        seen.append(gone() is None)
        opened(self, *args, **options)

    del first, second
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tenslib.Model, "__init__", watched)
        tensrun.load("pear", **CPU)
    assert seen == [True]
    third = weakref.ref(tensrun.load("pear"))
    tensrun.unload()
    assert third() is None


def test_settings_that_are_nothing_are_refused():
    with pytest.raises(TypeError, match="colour"):
        tensrun.load("apple", colour="red")
    with pytest.raises(TypeError, match="the same setting"):
        tensrun.run("apple", "Hi", temp=0, temperature=0, **CPU)
    # A misspelt one must not do nothing.
    with pytest.raises(TypeError, match="did you mean temperature"):
        tensrun.run("apple", "Hi", temprature=0, **CPU)
    with pytest.raises(TypeError, match="did you mean device"):
        tensrun.load("apple", devise="cpu")
    with pytest.raises(TypeError, match="tools: given to chat"):
        tensrun.chat("apple", **CPU).say("Hi", tools=[])
    with pytest.raises(TypeError, match="given to chat"):
        tensrun.chat("apple", **CPU).say("Hi", ctx=64)


def test_thinking_is_the_requests():
    from tensrun._chat import _split

    options, request = _split({"thinking": False, "ctx": 64, "temp": 0.5, "chat_template_kwargs": {"a": 1}})
    assert options == {"ctx": 64}
    assert request == {"temperature": 0.5, "chat_template_kwargs": {"a": 1, "enable_thinking": False}}


def test_a_picture_opens_the_models_projector(tmp_path, monkeypatch):
    # The tiny model's "projector" is no projector: that it is asked for is what can be seen here.
    opened = []
    real = tenslib.Model.__init__

    def watched(self, path, **options):
        opened.append(options)
        real(self, path, **{k: v for k, v in options.items() if k != "projector"})

    monkeypatch.setattr(tenslib.Model, "__init__", watched)
    projector = tensrun.models("pear")[0].path.parent / "mmproj-pear-F16.gguf"
    picture = tmp_path / "picture.png"
    picture.write_bytes(b"\x89PNG...")
    chat = tensrun.chat("pear", ctx=512, **CPU, **LETTERS)
    said = chat.say("Hello")
    with pytest.raises(tenslib.RequestError):
        chat.say("What is this?", images=picture)
    assert opened == [{"ctx": 512, "device": "cpu"}, {"ctx": 512, "device": "cpu", "projector": projector}]
    assert [m["content"] for m in chat.messages] == ["Hello", said]
    # run opens it once, with that from the start.
    tensrun.unload()
    opened.clear()
    with pytest.raises(tenslib.RequestError):
        tensrun.run("pear", "What is this?", images=[picture], **CPU)
    assert opened == [{"device": "cpu", "projector": projector}]
    # A model without one says so, and the chat goes on.
    chat = tensrun.chat("apple", **CPU, **LETTERS)
    monkeypatch.setattr(tenslib.Model, "__init__", real)
    with pytest.raises(FileNotFoundError, match="projector"):
        chat.say("What is this?", images=[picture])
    assert len(chat.say("Hello")) == 6


def test_a_model_is_served():
    with tensrun.serve("apple", port=0, **CPU) as server:
        body = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 6, "temperature": 0, "grammar": LETTERS["grammar"]})
        request = urllib.request.Request(server.url + "/v1/chat/completions", body.encode(), {"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        answer = json.load(opener.open(request, timeout=60))
        assert answer["choices"][0]["message"]["content"] == tensrun.run("apple", "Hi", **LETTERS)
    assert not server.running


def test_embeddings_as_an_array_are_the_same_numbers(tmp_path):
    np = pytest.importorskip("numpy")
    file = tmp_path / "embedder.gguf"
    file.write_bytes(tiny_model_bytes(pooling=1))
    texts = ["A cat on a mat", "A kitten on a rug"]
    lists, array = tensrun.embed(file, texts, **CPU), tensrun.embed(file, texts, numpy=True)
    assert array.shape == (2, 32) and np.array_equal(array, np.array(lists, dtype=np.float32))
    asked = tensrun.embed(file, texts[1], numpy=True)
    assert asked.shape == (32,) and np.argmax(array @ asked) == 1
    assert tensrun.embed(file, tuple(texts), numpy=True).shape == (2, 32)


def test_embeddings_have_a_model_of_their_own(monkeypatch):
    monkeypatch.setattr(tenslib.Model, "embed", lambda self, texts: [[float(len(t))] for t in texts])
    monkeypatch.setattr(tenslib.Model, "rerank", lambda self, query, documents, top_n=None: [{"index": 0, "relevance_score": 1.0}][:top_n])
    writer = tensrun.load("apple", **CPU)
    assert tensrun.embed("pear", "abc", **CPU) == [3.0]
    assert tensrun.embed("pear", ["a", "ab"]) == [[1.0], [2.0]]
    assert tensrun.rerank("pear", "a", ["b"], top_n=1) == [{"index": 0, "relevance_score": 1.0}]
    # Neither closed the other.
    assert tensrun.load("apple") is writer


def test_a_projector_is_fetched_from_the_models_own_repository(monkeypatch, tmp_path):
    from tensrun._models import _projector

    path = tensrun.models("apple")[0].path
    fetched = []
    monkeypatch.setattr(_models, "_published", lambda repo, commit: ["apple-F32.gguf", "mmproj-apple-Q8_0.gguf", "mmproj-apple-F16.gguf"])
    monkeypatch.setattr(tenslib, "pull", lambda name, progress=None: fetched.append(name) or tmp_path / "mmproj.gguf")
    # Not where the person asked for no network, nor where downloads were refused.
    with pytest.raises(FileNotFoundError, match="projector="):
        _projector(path, True)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    with pytest.raises(FileNotFoundError):
        _projector(path, False)
    assert fetched == []
    assert _projector(path, True) == tmp_path / "mmproj.gguf"
    assert fetched == ["test/apple:mmproj-apple-F16.gguf@0123456789abcdef0123456789abcdef01234567"]


def test_a_draft_and_a_projector_may_be_named(monkeypatch):
    opened = []
    monkeypatch.setattr(tenslib.Model, "__init__", lambda self, path, **options: opened.append(options))
    pear = tensrun.models("pear")[0].path
    tensrun.load("apple", draft="pear", projector="test/pear:mmproj-pear-F16.gguf")
    assert opened == [{"draft": pear, "projector": pear.parent / "mmproj-pear-F16.gguf"}]


def test_an_answer_fits_a_schema():
    schema = {"type": "object", "properties": {"a": {"type": "boolean"}}, "required": ["a"], "additionalProperties": False}

    class Like:  # as a Pydantic model's class
        @staticmethod
        def model_json_schema():
            return schema

    for form in (schema, Like):
        assert json.loads(tensrun.run("apple", "Hi", schema=form, max_tokens=100, seed=1, **CPU))["a"] in (True, False)


def test_a_full_context_is_said_and_the_chat_goes_on():
    chat = tensrun.chat("apple", ctx=64, **CPU, **LETTERS)
    with pytest.raises(tensrun.RequestError, match="context"):
        for _ in range(20):
            chat.say("Hello there")
    assert len(chat.messages) % 2 == 0
    chat.reset()
    assert len(chat.say("Hello there")) == 6


def test_a_file_written_again_is_opened_again(tiny, tmp_path):
    file = tmp_path / "mine.gguf"
    file.write_bytes(tiny.read_bytes())
    first = tensrun.load(file, **CPU)
    assert tensrun.load(file) is first
    new = tmp_path / "new.gguf"
    new.write_bytes(tiny.read_bytes())
    os.utime(new, ns=(1, 1))
    try:
        new.replace(file)
    except PermissionError:
        pytest.skip("this system keeps the file of an open model as it is")      # Windows: see the next test
    second = tensrun.load(file)
    assert second is not first
    assert tensrun.load(file) is second


def test_after_unload_the_file_may_be_written_again(tiny, tmp_path):
    # What a program that makes one file over and over does on Windows, where the file of an open model can't be written.
    file = tmp_path / "mine.gguf"
    for _ in range(3):
        file.write_bytes(tiny.read_bytes())
        assert len(tensrun.run(file, "Hello", **CPU, **LETTERS)) == 6
        tensrun.unload()


def test_the_devices_are_tenslibs():
    found = tensrun.devices()
    assert found[-1].id == "cpu" and all(isinstance(d, tensrun.Device) for d in found)
    assert tensrun.load("apple", device=found[-1].id, context=64).info["device"] == "cpu"
    tensrun.unload()
