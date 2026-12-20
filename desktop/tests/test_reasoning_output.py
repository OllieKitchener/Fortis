"""Reasoning-model output handling (regression for: reasoning shown in chat,
answer cut off at </think>, and report JSON coming back malformed)."""
import asyncio
import sys
import types

import pytest

import engine.llama_engine as le
from core.config import settings


def _run_filter(chunks, assume_reasoning=False):
    f = le._ThinkFilter(assume_reasoning)
    out = "".join(f.feed(c) for c in chunks)
    return out + f.finish()


# ---- the streaming filter -------------------------------------------------

def test_template_opened_reasoning_is_dropped_and_answer_kept():
    # Qwen3.5-style: <think> is in the prompt, so output is reasoning, </think>, answer
    chunks = ["I should emphasise audits. ", "They want a checklist.\n", "</think>", "\n\n## Report\n", "Use MFA."]
    assert _run_filter(chunks, assume_reasoning=True) == "## Report\nUse MFA."


def test_explicit_think_block_is_dropped():
    chunks = ["<think>", "plan the answer", "</think>", "Final answer."]
    assert _run_filter(chunks) == "Final answer."


def test_tags_split_across_chunks():
    chunks = ["<thi", "nk>reason", "ing</th", "ink>Answer ", "here"]
    assert _run_filter(chunks) == "Answer here"
    assert _run_filter(["x" * 40, " reasoning</th", "ink>Done"], assume_reasoning=True) == "Done"


def test_plain_model_streams_unchanged_after_probe():
    text = "A normal answer from a non-reasoning model, streamed in small pieces."
    chunks = [text[i:i + 5] for i in range(0, len(text), 5)]
    assert _run_filter(chunks) == text


def test_short_plain_answer_is_flushed_at_end():
    assert _run_filter(["OK"]) == "OK"


def test_reasoning_model_that_answers_directly_is_not_lost():
    # assume_reasoning but the model skipped thinking: no tags at all
    assert _run_filter(["Direct answer."], assume_reasoning=True) == "Direct answer."


def test_cut_off_while_thinking_reports_no_answer():
    out = _run_filter(["<think>", "still thinking and thinking..."])
    assert out == le.NO_ANSWER_MSG


# ---- non-streaming clean-up ----------------------------------------------

def test_clean_variants():
    assert le._clean("reasoning</think>\n\nAnswer") == "Answer"
    assert le._clean("<think>only reasoning, truncated") == ""
    assert le._clean("  plain  ") == "plain"


def test_stop_tokens_do_not_include_think_close():
    assert "</think>" not in le._STOP_TOKENS


# ---- engine integration with a fake model ---------------------------------

class _FakeModel:
    def __init__(self, template, replies):
        self.metadata = {"tokenizer.chat_template": template}
        self.chat_format = "chat_template.default"
        self.calls = []
        self._replies = replies

    def create_chat_completion(self, **kw):
        self.calls.append(("plain", kw))
        return self._reply(kw)

    def _reply(self, kw):
        text = self._replies
        if kw.get("stream"):
            return iter([{"choices": [{"delta": {"content": t}}]} for t in text])
        return {"choices": [{"message": {"content": "".join(text)}}]}


@pytest.fixture
def state(monkeypatch):
    saved = dict(le._STATE)
    yield le._STATE
    le._STATE.clear(); le._STATE.update(saved)


def _install(state, model, monkeypatch):
    state.update(model=model, path="x.gguf", error=None)
    state["think_template"], state["think_toggle"] = le._template_flags(model)
    monkeypatch.setattr(le, "ensure_loaded", lambda: None)


def test_template_flags():
    assert le._template_flags(_FakeModel("{% if enable_thinking %}<think>{% endif %}", [])) == (True, True)
    assert le._template_flags(_FakeModel("<think>\n", [])) == (True, False)
    assert le._template_flags(_FakeModel("plain", [])) == (False, False)


def test_thinking_switch_is_passed_to_the_template(state, monkeypatch):
    model = _FakeModel("{% if enable_thinking %}<think>{% endif %}", ["Hello"])
    _install(state, model, monkeypatch)
    seen = {}
    def handler(llama, **kw):
        seen.update(kw)
        return model._reply(kw)
    monkeypatch.setattr(le, "_handler_for", lambda llm: handler)
    monkeypatch.setattr(settings, "thinking", False)
    asyncio.run(le.chat([{"role": "user", "content": "hi"}]))
    assert seen["enable_thinking"] is False
    assert not le._assume_reasoning()          # nothing to filter: thinking is off


def test_always_thinking_model_is_filtered_end_to_end(state, monkeypatch):
    # R1-style: no enable_thinking switch, reasoning always emitted
    model = _FakeModel("<think>\n", ["I need to plan.", "</think>", "The report."])
    _install(state, model, monkeypatch)
    assert le._assume_reasoning()
    assert asyncio.run(le.chat([{"role": "user", "content": "report"}])) == "The report."

    async def collect():
        return "".join([t async for t in le.chat_stream([{"role": "user", "content": "report"}])])
    assert asyncio.run(collect()) == "The report."


def test_truncated_reasoning_raises_clear_error(state, monkeypatch):
    model = _FakeModel("<think>\n", ["<think>never finishes thinking"])
    _install(state, model, monkeypatch)
    with pytest.raises(RuntimeError, match="token budget"):
        asyncio.run(le.chat([{"role": "user", "content": "x"}]))


def test_json_mode_requests_grammar_and_falls_back(state, monkeypatch):
    model = _FakeModel("plain", ['{"a": 1}'])
    _install(state, model, monkeypatch)
    monkeypatch.setattr(settings, "json_grammar", True)
    assert asyncio.run(le.chat([{"role": "user", "content": "j"}], json_mode=True)) == '{"a": 1}'
    assert model.calls[-1][1]["response_format"] == {"type": "json_object"}

    # a backend that rejects the grammar still works, free-form
    orig = model.create_chat_completion
    def picky(**kw):
        if "response_format" in kw:
            raise ValueError("grammar unsupported")
        return orig(**kw)
    model.create_chat_completion = picky
    assert asyncio.run(le.chat([{"role": "user", "content": "j"}], json_mode=True)) == '{"a": 1}'


def test_reasoning_models_get_extra_token_headroom(state, monkeypatch):
    state.update(think_template=True, think_toggle=False)
    monkeypatch.setattr(settings, "n_ctx", 8192)
    msgs = [{"role": "user", "content": "x" * 3000}]
    assert le._generation_limit(msgs, 2048) > 2048
    assert le._generation_limit(msgs, 2048) <= 4096
    state.update(think_template=False)
    assert le._generation_limit(msgs, 2048) == 2048
