"""'Only one report works': the retry loop validates inside the loop, tells the model what was wrong, resets the
context, changes the sampling, relaxes the grammar and finally salvages a partial report."""
import asyncio
import json
import os

import pytest

import core.analysis as analysis
from core.config import settings
from core.errors import GenerationTruncated
from core.reports.schema import SecurityReport

FINDING = {"title": "Open SSH", "severity": "High", "description": "d", "evidence": "e", "source_file": None,
           "framework": None, "control_id": None, "remediation": "Close it. Then verify."}
FULL = {"title": "T", "client_context": "c", "scope": "s", "executive_summary": "e", "overall_risk_rating": "High",
        "recommendations_summary": ["Close SSH"], "findings": [FINDING], "diagram": None}


class FakeModel:
    """Scripted replies, recording the arguments of every call. `resets` counts context resets between calls."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.resets = 0

    async def chat(self, messages, **kw):
        self.calls.append({"user": messages[1]["content"], **kw})
        r = self.replies.pop(0) if self.replies else self.replies_default
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)

    replies_default = "not json"


@pytest.fixture
def model(monkeypatch):
    def install(*replies):
        m = FakeModel(replies)
        monkeypatch.setattr(analysis, "chat", m.chat)
        monkeypatch.setattr(analysis, "_reset_model_context", lambda: setattr(m, "resets", m.resets + 1))
        return m
    return install


def run(coro):
    return asyncio.run(coro)


def call(validate=analysis._validate_report, salvage=analysis._salvage_report):
    return run(analysis._call_json("system", "USER-PROMPT", validate=validate, salvage=salvage, label="test"))


# ---------- schema failures are retried (they used to fail instantly) ----------

def test_valid_json_with_missing_fields_is_retried_and_the_model_is_told_why(model):
    m = model({"findings": [FINDING]}, FULL)                     # 1st: JSON is fine but required fields are missing
    report = call()
    assert isinstance(report, SecurityReport) and len(m.calls) == 2
    retry_prompt = m.calls[1]["user"]
    assert retry_prompt.startswith("USER-PROMPT") and "Your previous answer was rejected" in retry_prompt
    assert "missing required fields" in retry_prompt and "overall_risk_rating" in retry_prompt


def test_empty_object_is_rejected_then_fixed(model):
    m = model({}, FULL)
    assert call().title == "T" and len(m.calls) == 2


def test_retries_change_the_sampling_and_reset_the_context(model):
    m = model({}, {}, FULL)
    call()
    assert [c["temperature"] for c in m.calls] == [0.1, 0.3, 0.3]     # a retry is not a replay of the same dice roll
    assert m.resets == 2                                              # clean model state before each retry
    assert "use_grammar" not in m.calls[0] and "use_grammar" not in m.calls[1]
    assert m.calls[2]["use_grammar"] is False                         # last attempt: free-form JSON, no grammar


def test_first_attempt_success_makes_exactly_one_call_and_no_reset(model):
    m = model(FULL)
    call()
    assert len(m.calls) == 1 and m.resets == 0 and "rejected" not in m.calls[0]["user"]


@pytest.mark.parametrize("bad,reason", [
    ("", "empty response"),
    ("   \n", "empty response"),
    ("I cannot help with that.", "not valid JSON"),
    ("[1, 2]", "not an object"),
    ('{"title": "cut off', "not valid JSON"),
])
def test_unusable_replies_are_retried_with_a_specific_reason(model, bad, reason):
    m = model(bad, FULL)
    assert call().title == "T"
    assert reason in m.calls[1]["user"]


# ---------- the 'works once, then fails' scenario ----------

def test_a_model_with_stale_state_recovers_through_the_reset_retry(monkeypatch):
    """Simulates the reported symptom: report 1 works; afterwards the model answers garbage until its context is
    reset. The loop must get report 2 through its first retry instead of failing with 'malformed output'."""
    state = {"stale": False, "calls": 0, "resets": 0}

    async def chat(messages, **kw):
        state["calls"] += 1
        if state["stale"]:
            return "\u0000\u0000 ??? garbage from a stale context"
        state["stale"] = True                                         # every successful call leaves it stale
        return json.dumps(FULL)

    def reset():
        state["resets"] += 1
        state["stale"] = False

    monkeypatch.setattr(analysis, "chat", chat)
    monkeypatch.setattr(analysis, "_reset_model_context", reset)
    first = call()
    second = call()                                                   # used to raise MalformedModelOutput
    third = call()
    assert first.title == second.title == third.title == "T"
    assert state["resets"] == 2 and state["calls"] == 5               # report 2 and 3 each needed one retry


# ---------- salvage and the final error ----------

def test_partial_report_is_salvaged_after_all_retries_fail_validation(model):
    partial = {"title": "T", "findings": [FINDING, {"title": "half a finding"}]}
    m = model(partial, partial, partial)
    report = call()
    assert len(m.calls) == 3 and report.overall_risk_rating == "High"       # derived from the findings
    assert len(report.findings) == 1                                         # the unfinished finding is dropped
    assert report.recommendations_summary and "incomplete" in report.executive_summary
    assert "missing required fields" in report.executive_summary             # says WHY it is not the model's full output


def test_nothing_to_salvage_gives_a_specific_error_and_a_diagnostic_file(model):
    model("garbage one", "garbage two", "x" * 5000)
    with pytest.raises(analysis.MalformedModelOutput) as e:
        call()
    msg = str(e.value)
    assert msg.startswith("Analysis model returned malformed output. Try again.")
    assert "Reason:" in msg and "not valid JSON" in msg and "last_failure.json" in msg
    diag = json.load(open(os.path.join(settings.diagnostics_dir, "last_failure.json")))
    assert diag["stage"] == "test" and len(diag["attempts"]) == 3 and diag["n_ctx"] == settings.n_ctx
    assert diag["attempts"][2]["raw_len"] == 5000 and len(diag["attempts"][2]["raw_head"]) == 300
    assert [a["grammar"] for a in diag["attempts"]] == [True, True, False]
    assert "USER-PROMPT" not in json.dumps(diag)                            # prompts (client data) are not stored


def test_without_a_salvage_function_a_validation_failure_is_still_an_error(model):
    model({}, {}, {})
    with pytest.raises(analysis.MalformedModelOutput, match="missing required fields"):
        call(salvage=None)


def test_engine_errors_are_never_retried_or_relabelled(model):
    m = model(RuntimeError("model is busy"))
    with pytest.raises(RuntimeError, match="busy"):
        call()
    assert len(m.calls) == 1 and m.resets == 0


# ---------- truncation interplay (kept from before) ----------

def test_truncated_but_repairable_output_is_validated_and_returned(model):
    cut = json.dumps(FULL)[:-1] + ', "x": {"a'
    model(GenerationTruncated(cut, 3072))
    assert call().title == "T"


def test_truncation_gets_one_bigger_budget_then_a_specific_error(model, monkeypatch):
    monkeypatch.setattr(settings, "n_ctx", 32768)
    monkeypatch.setattr(settings, "report_max_tokens", 0)
    m = model(GenerationTruncated("???", 3072), GenerationTruncated("???", 6144))
    with pytest.raises(analysis.MalformedModelOutput, match="output limit"):
        call()
    assert len(m.calls) == 2 and m.calls[1]["max_tokens"] > m.calls[0]["max_tokens"]


# ---------- map step is lenient ----------

def test_map_output_is_coerced_not_rejected():
    v = analysis._validate_map
    assert v({}) == {"findings": [], "key_points": []}
    assert v({"findings": "none", "key_points": "x"}) == {"findings": [], "key_points": []}
    assert v({"findings": [{"title": "a"}, "junk", 3], "key_points": ["k", {"x": 1}, 7]}) == \
        {"findings": [{"title": "a"}], "key_points": ["k", "7"]}


def test_a_quiet_map_batch_is_not_retried(model):
    m = model({})
    assert run(analysis._call_json("sys", "u", validate=analysis._validate_map)) == {"findings": [], "key_points": []}
    assert len(m.calls) == 1


# ---------- end to end: two real reports in a row ----------

def test_two_reports_in_a_row_both_succeed_even_if_the_first_attempt_of_the_second_is_bad(model, client_two=None):
    from fastapi.testclient import TestClient
    import uuid
    from server.app import app
    m = model(FULL, {"title": "only a title"}, FULL)                 # report 2's first answer is schema-invalid
    with TestClient(app) as client:
        eng = client.post("/engagements", json={"client_name": "RetryCo", "engagement_name": uuid.uuid4().hex[:8]}).json()["id"]
        client.post("/upload", data={"engagement_id": eng}, files={"file": ("n.txt", b"password=hunter2 on web01\n")})
        for _ in range(2):
            r = client.post("/report/generate", json={"engagement_id": eng, "format": "pdf", "allow_stub": True})
            assert r.status_code == 200, r.text
            assert r.json()["findings_count"] == 1
    assert len(m.calls) == 3
