"""A conversation that outgrows the model's context. The tiny model has a token for each letter, so sizes are easy to follow."""

import contextlib
import json

import pytest
import tenslib

import tensrun

LETTERS = {"max_tokens": 20, "temp": 0, "grammar": "root ::= [a-z] root", "device": "cpu"}


def talk(chat, times, text="A question of about forty letters, number"):
    """Says so many things, and how many tokens of the answers were written each time."""
    written = []
    for n in range(times):
        chat.say(f"{text} {n}.")
        written.append(chat.reply.usage["completion_tokens"])
    return written


def whole(messages):
    """Questions and their answers in turn, after the system message if there is one."""
    roles = [m["role"] for m in messages if m["role"] != "system"]
    return roles == ["user", "assistant"] * (len(roles) // 2)


def test_without_it_a_full_conversation_is_an_error():
    chat = tensrun.chat("apple", ctx=300, **LETTERS)
    with pytest.raises(tensrun.RequestError) as full:
        talk(chat, 20)
    assert full.value.type == "exceed_context_size_error"
    assert chat.forgotten == [] and whole(chat.messages)


def test_the_oldest_are_forgotten_and_no_answer_is_cut_short():
    chat = tensrun.chat("apple", ctx=400, when_full="forget", system="Be kind.", **LETTERS)
    assert talk(chat, 20) == [20] * 20
    assert chat.messages[0] == {"role": "system", "content": "Be kind."} and whole(chat.messages)
    # Nothing is lost and nothing is said twice: what was forgotten and what is left are the conversation.
    asked = [m["content"] for m in [*chat.forgotten, *chat.messages] if m["role"] == "user"]
    assert asked == [f"A question of about forty letters, number {n}." for n in range(20)]
    assert whole(chat.forgotten) and all(m["role"] != "system" for m in chat.forgotten)
    chat.reset()
    assert chat.forgotten == [] and len(chat.messages) == 1


def test_room_is_made_once_in_many_questions():
    chat = tensrun.chat("apple", ctx=1500, when_full="forget", **LETTERS)
    sizes = []
    for n in range(40):
        talk(chat, 1)
        sizes.append(len(chat.forgotten))
    assert 1 <= len(set(sizes)) - 1 <= 5      # 40 questions of some 80 tokens, and half of 1500 free each time


def test_a_summary_takes_their_place(monkeypatch):
    asked = []
    real = tenslib.Model.chat

    def chat_(self, messages, **request):
        if isinstance(messages, str):
            asked.append(messages)
            return contextlib.nullcontext([tenslib.Piece("answer", f"Summary {len(asked)}.")])
        return real(self, messages, **request)

    monkeypatch.setattr(tenslib.Model, "chat", chat_)
    chat = tensrun.chat("apple", ctx=1200, when_full="summary", system="Be kind.", **LETTERS)
    assert talk(chat, 40) == [20] * 40
    assert len(asked) > 1 and "number 0." in asked[0]
    summaries = [m for m in chat.messages if m["role"] == "user" and "summary of what we said" in m["content"]]
    assert len(summaries) == 1 and summaries[0] is chat.messages[1] and summaries[0]["content"].endswith(f"Summary {len(asked)}.")
    # The one before is in what the next was made from, and not among what the person said.
    assert "Summary 1." in "".join(asked[1:])
    said = [m["content"] for m in [*chat.forgotten, *chat.messages] if m["role"] == "user" and m is not summaries[0]]
    assert said == [f"A question of about forty letters, number {n}." for n in range(40)]
    assert whole(chat.messages) and whole(chat.forgotten)


def test_the_model_itself_sums_up():
    chat = tensrun.chat("apple", ctx=1200, when_full="summary", **LETTERS)
    assert talk(chat, 25) == [20] * 25
    assert chat.forgotten and whole(chat.messages)


@pytest.mark.parametrize("how", ["forget", "summary"])
def test_a_message_too_long_by_itself_is_an_error_and_forgets_nothing(how):
    chat = tensrun.chat("apple", ctx=300, when_full=how, **LETTERS)
    talk(chat, 2)
    before = list(chat.messages)
    with pytest.raises(tensrun.RequestError):
        chat.say("long " * 100)
    assert chat.messages == before and chat.forgotten == []
    talk(chat, 1)


@pytest.mark.parametrize("how", ["forget", "summary"])
def test_a_saved_conversation_longer_than_the_context_is_carried_on(how):
    long = tensrun.chat("apple", ctx=2000, **LETTERS)
    talk(long, 20)
    chat = tensrun.chat("apple", ctx=1000, when_full=how, **LETTERS)
    chat.messages = json.loads(json.dumps(long.messages))
    assert talk(chat, 1) == [20]
    assert len(chat.forgotten) >= 16


def test_when_it_was_longer_than_it_looked(monkeypatch):
    chat = tensrun.chat("apple", ctx=500, when_full="forget", **LETTERS)
    talk(chat, 3)
    monkeypatch.setattr(tensrun.Chat, "_size", lambda self, messages: 2 * len(messages))      # as with pictures, which have no text
    chat._unseen = 0
    talk(chat, 8)
    assert chat.forgotten and whole(chat.messages) and whole(chat.forgotten)


def test_a_question_goes_with_all_that_answered_it():
    def look(what: str) -> str:
        """Looks something up."""
        return "found " * 10

    call = {"id": "1", "type": "function", "function": {"name": "look", "arguments": '{"what": "x"}'}}
    chat = tensrun.chat("apple", ctx=600, when_full="forget", **LETTERS)
    chat.messages = [
        {"role": "user", "content": "Look."}, {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "1", "content": look("x")}, {"role": "assistant", "content": "There."},
    ]
    first = list(chat.messages)
    talk(chat, 12)
    assert chat.forgotten[:4] == first and whole(chat.forgotten[4:]) and whole(chat.messages)


def test_streams_and_steps_too():
    chat = tensrun.chat("apple", ctx=300, when_full="forget", **LETTERS)
    for n in range(10):
        assert len("".join(chat.say(f"Question {n} of some length, as they are.", stream=True))) == 20
        assert len("".join(s for s in chat.steps("And this one as well.") if isinstance(s, str))) == 20
    assert chat.forgotten


def test_a_misspelt_one_is_said_before_the_model_is_opened():
    with pytest.raises(ValueError, match="forget"):
        tensrun.chat("no such model", when_full="forgot")
    with pytest.raises(TypeError, match="given to chat"):
        tensrun.chat("apple", **LETTERS).say("Hello", when_full="forget")


def test_with_too_little_room_for_a_summary_they_are_forgotten():
    chat = tensrun.chat("apple", ctx=400, when_full="summary", **LETTERS)
    assert talk(chat, 10) == [20] * 10
    assert chat.forgotten and not any("summary of what" in m["content"] for m in chat.messages)
