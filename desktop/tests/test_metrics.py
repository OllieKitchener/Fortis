"""Built-in latency metrics: sample maths, persistence, scopes, engine instrumentation, API."""
import asyncio
import json
import os
import threading
import time

import pytest
from fastapi.testclient import TestClient

import engine.llama_engine as le
from core import metrics
from core.config import settings
from core.metrics import Recorder, Sample


def _s(kind="chat", **kw):
    base = dict(ts=time.time(), kind=kind, total_s=2.0, gen_s=1.5, completion_tokens=30, prompt_tokens=300)
    base.update(kw)
    return metrics.record(**{k: v for k, v in base.items() if k != "ts"}, ) if False else metrics.recorder.add(Sample(**base))


# ---------- derived numbers ----------

def test_sample_derives_throughput_numbers():
    s = Sample(ts=1, kind="stream", total_s=5.123456, gen_s=4.0, ttft_s=1.0, completion_tokens=61, prompt_tokens=500).finish()
    assert s.tps == pytest.approx(15.25)                         # 61 tokens / 4.0 s overall
    assert s.decode_tps == pytest.approx(20.0)                   # 60 tokens / 3.0 s after the first token
    assert s.prefill_tps == pytest.approx(500.0)                 # 500 prompt tokens / 1.0 s to first token
    assert s.total_s == 5.123                                    # rounded for readability


def test_non_streaming_sample_has_no_ttft_based_numbers():
    s = Sample(ts=1, kind="chat", total_s=3, gen_s=2, completion_tokens=40).finish()
    assert s.tps == 20.0 and s.decode_tps is None and s.prefill_tps is None and s.ttft_s is None


def test_zero_tokens_or_time_do_not_divide_by_zero():
    s = Sample(ts=1, kind="chat", total_s=0, gen_s=0, completion_tokens=0).finish()
    assert s.tps is None


# ---------- recorder ----------

def test_summary_statistics():
    for t in (1, 2, 3, 4, 100):
        _s(total_s=t, completion_tokens=10, gen_s=1.0)
    _s(ok=False, error="boom", total_s=9)
    summ = metrics.recorder.summary()["chat"]
    assert summ["count"] == 6 and summ["errors"] == 1
    assert summ["total_s"]["p50"] == 3 and summ["total_s"]["max"] == 100 and summ["total_s"]["p95"] == 100
    assert summ["tps_mean"] == 10.0 and summ["model_calls"] == 6


def test_summary_filters_by_kind_and_window():
    for _ in range(5):
        _s("chat")
    _s("json")
    assert set(metrics.recorder.summary()) == {"chat", "json"}
    assert set(metrics.recorder.summary(kind="json")) == {"json"}
    assert metrics.recorder.summary(last=2)["chat"]["count"] == 2


def test_recent_returns_newest_last_and_respects_kind():
    for i in range(5):
        _s("chat", completion_tokens=i)
    _s("json", completion_tokens=99)
    assert [s.completion_tokens for s in metrics.recorder.recent(3, "chat")] == [2, 3, 4]
    assert metrics.recorder.recent(1)[0].kind == "json"


def test_samples_survive_a_restart():
    _s("chat", completion_tokens=7)
    fresh = Recorder()                                           # a new process reading the same file
    assert [s.completion_tokens for s in fresh.recent(5)] == [7]


def test_corrupt_lines_in_the_log_are_skipped():
    _s("chat")
    with open(os.path.join(settings.metrics_dir, "latency.jsonl"), "a") as f:
        f.write("{broken\n[]\n")
    assert len(Recorder().recent(10)) == 1


def test_log_rotates_when_it_grows_too_large(monkeypatch):
    monkeypatch.setattr(metrics, "MAX_FILE_BYTES", 400)
    for _ in range(10):
        _s("chat")
    names = os.listdir(settings.metrics_dir)
    assert "latency.jsonl.1" in names and os.path.getsize(os.path.join(settings.metrics_dir, "latency.jsonl")) < 2000


def test_unwritable_log_never_breaks_recording(monkeypatch):
    monkeypatch.setattr(settings, "metrics_dir", os.path.join(os.devnull, "nope"))   # cannot be created
    metrics.recorder._loaded_from = None
    _s("chat")
    assert len(metrics.recorder.recent(5)) == 1


def test_reset_clears_memory_and_file():
    _s("chat")
    metrics.recorder.reset()
    assert metrics.recorder.recent(5) == [] and not os.path.exists(os.path.join(settings.metrics_dir, "latency.jsonl"))


def test_csv_export_has_a_header_and_one_row_per_sample():
    _s("chat"); _s("json")
    rows = metrics.recorder.to_csv().strip().splitlines()
    assert rows[0].startswith("ts,kind,ok,error,model,backend") and len(rows) == 3


def test_concurrent_recording_is_safe():
    def worker():
        for _ in range(50):
            _s("chat")
    threads = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert len(metrics.recorder.recent(1000)) == 400


# ---------- scopes (a whole report / triage run as one measurement) ----------

def test_scope_aggregates_the_calls_made_inside_it():
    with metrics.scope("report", note="pdf") as sc:
        _s("json", total_s=2, gen_s=1.5, completion_tokens=100, prompt_tokens=50, queue_s=0.5)
        _s("json", total_s=3, gen_s=2.5, completion_tokens=200, prompt_tokens=70, queue_s=0.1)
    agg = sc.aggregate
    assert agg.kind == "report" and agg.calls == 2 and agg.completion_tokens == 300 and agg.prompt_tokens == 120
    assert agg.gen_s == pytest.approx(4.0) and agg.tps == 75.0 and agg.ok and agg.note == "pdf"
    assert agg.total_s >= 0                                      # wall time of the block
    kinds = [s.kind for s in metrics.recorder.recent(10)]
    assert kinds == ["json", "json", "report"]                   # the aggregate is stored too, once


def test_scope_records_failures_and_reraises():
    with pytest.raises(ValueError):
        with metrics.scope("report") as sc:
            _s("json")
            raise ValueError("model exploded")
    assert sc.aggregate.ok is False and "model exploded" in sc.aggregate.error and sc.aggregate.calls == 1


def test_calls_outside_a_scope_are_not_attributed_to_it():
    _s("chat")
    with metrics.scope("report") as sc:
        pass
    assert sc.aggregate.calls == 0


def test_scope_isolation_between_concurrent_tasks():
    async def task(n):
        with metrics.scope("triage") as sc:
            for _ in range(n):
                _s("json"); await asyncio.sleep(0)
        return sc.aggregate.calls

    async def main():
        return await asyncio.gather(task(2), task(5), task(3))
    assert asyncio.run(main()) == [2, 5, 3]


def test_describe_is_a_short_human_line():
    s = Sample(ts=1, kind="report", total_s=42.123, calls=7, completion_tokens=1834, tps=31.2)
    assert metrics.describe(s) == "42.1 s (7 model calls, 1834 tokens, 31.2 tok/s)"
    assert metrics.describe(Sample(ts=1, kind="chat", total_s=1.0)) == "1.0 s"


# ---------- engine instrumentation ----------

class _Llm:
    """A fake llama.cpp model: counts resets, reports usage, can stream with delays."""
    def __init__(self, text="Hello there world", delay=0.0):
        self.text, self.delay = text, delay
        self.resets = 0
        self.metadata = {}
        self._ctx = type("Ctx", (), {"kv_cache_clear": lambda s, outer=self: setattr(outer, "cleared", getattr(outer, "cleared", 0) + 1)})()

    def reset(self):
        self.resets += 1

    def tokenize(self, data, add_bos=False):
        return list(range(max(1, len(data) // 4)))

    def create_chat_completion(self, **kw):
        if kw.get("stream"):
            def gen():
                for w in self.text.split(" "):
                    time.sleep(self.delay)
                    yield {"choices": [{"delta": {"content": w + " "}}]}
            return gen()
        return {"choices": [{"message": {"content": self.text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 42, "completion_tokens": 9}}


@pytest.fixture
def engine(monkeypatch):
    llm = _Llm()
    saved = dict(le._STATE)
    le._STATE.update(model=llm, path="/models/Qwen3-4B-Q4_K_M.gguf", error=None, offload_level=33,
                     think_template=False, think_toggle=False)
    monkeypatch.setattr(le, "ensure_loaded", lambda: None)
    monkeypatch.setattr(le, "_backend_wheel", lambda: "vulkan")
    monkeypatch.setattr(settings, "n_ctx", 8192)
    yield llm
    le._STATE.clear(); le._STATE.update(saved)


def test_chat_records_a_sample_with_the_backend_reported_usage(engine):
    out = asyncio.run(le.chat([{"role": "user", "content": "hi"}]))
    assert out == "Hello there world"
    s = metrics.recorder.recent(1)[0]
    assert s.kind == "chat" and s.ok and s.prompt_tokens == 42 and s.completion_tokens == 9
    assert (s.model, s.backend, s.n_gpu_layers, s.n_ctx) == ("Qwen3-4B-Q4_K_M.gguf", "vulkan", 33, 8192)
    assert s.total_s >= s.gen_s >= 0 and s.tps is not None


def test_json_calls_are_their_own_kind(engine):
    engine.text = '{"a": 1}'
    asyncio.run(le.chat([{"role": "user", "content": "j"}], json_mode=True))
    assert metrics.recorder.recent(1)[0].kind == "json"


def test_missing_usage_falls_back_to_tokenizer_counts(engine):
    engine.create_chat_completion = lambda **kw: {"choices": [{"message": {"content": "x" * 40}, "finish_reason": "stop"}]}
    asyncio.run(le.chat([{"role": "user", "content": "y" * 80}]))
    s = metrics.recorder.recent(1)[0]
    assert s.completion_tokens == 10 and s.prompt_tokens >= 20


def test_failed_calls_are_recorded_as_errors(engine):
    engine.create_chat_completion = lambda **kw: (_ for _ in ()).throw(RuntimeError("gpu hung"))
    with pytest.raises(RuntimeError):
        asyncio.run(le.chat([{"role": "user", "content": "hi"}]))
    s = metrics.recorder.recent(1)[0]
    assert not s.ok and "gpu hung" in s.error


def test_model_load_time_is_reported_as_queue_time(engine, monkeypatch):
    monkeypatch.setattr(le, "ensure_loaded", lambda: time.sleep(0.2))
    asyncio.run(le.chat([{"role": "user", "content": "hi"}]))
    assert metrics.recorder.recent(1)[0].queue_s >= 0.2


def test_streaming_records_time_to_first_token_and_decode_speed(engine):
    engine.text, engine.delay = "one two three four five six", 0.05
    async def run():
        return "".join([t async for t in le.chat_stream([{"role": "user", "content": "hi"}])])
    assert asyncio.run(run()).split() == ["one", "two", "three", "four", "five", "six"]
    s = metrics.recorder.recent(1)[0]
    assert s.kind == "stream" and s.ok and s.completion_tokens == 6
    assert s.ttft_s is not None and 0.04 <= s.ttft_s < 0.5
    assert s.first_visible_s >= s.ttft_s - 0.01
    assert s.decode_tps is not None and 5 < s.decode_tps < 60           # ~20 tok/s at 50 ms per token
    assert s.total_s >= s.gen_s >= 0.25


def test_a_cancelled_stream_is_recorded_not_lost(engine):
    engine.text, engine.delay = "a b c d e f g h i j", 0.05
    async def run():
        gen = le.chat_stream([{"role": "user", "content": "hi"}])
        await gen.__anext__()
        await gen.aclose()                                              # the user closed the window
    asyncio.run(run())
    s = metrics.recorder.recent(1)[0]
    assert s.kind == "stream" and not s.ok and "cancelled" in s.error


def test_report_scope_collects_engine_calls(engine):
    engine.text = '{"findings": []}'
    async def run():
        with metrics.scope("report") as sc:
            for _ in range(3):
                await le.chat([{"role": "user", "content": "j"}], json_mode=True)
        return sc.aggregate
    agg = asyncio.run(run())
    assert agg.calls == 3 and agg.completion_tokens == 27 and agg.prompt_tokens == 126


# ---------- clean context before independent requests ----------

def test_every_independent_request_starts_from_a_clean_context(engine):
    asyncio.run(le.chat([{"role": "user", "content": "one"}]))
    asyncio.run(le.chat([{"role": "user", "content": "two"}], json_mode=True))
    assert engine.resets == 2 and getattr(engine, "cleared", 0) == 2


def test_streaming_requests_are_reset_too(engine):
    async def run():
        return [t async for t in le.chat_stream([{"role": "user", "content": "hi"}])]
    asyncio.run(run())
    assert engine.resets == 1


def test_prompt_cache_option_keeps_state_for_plain_chat_but_never_for_json(engine, monkeypatch):
    monkeypatch.setattr(settings, "prompt_cache", True)
    asyncio.run(le.chat([{"role": "user", "content": "chat"}]))
    assert engine.resets == 0
    asyncio.run(le.chat([{"role": "user", "content": "j"}], json_mode=True))
    assert engine.resets == 1                                           # analysis calls are never allowed stale state


def test_reset_context_is_safe_without_a_model_or_with_a_odd_one(engine):
    le._reset_llm_context(object())                                     # no reset(), no _ctx: must not raise
    saved = le._STATE["model"]
    le._STATE["model"] = None
    le.reset_context()
    le._STATE["model"] = saved
    le.reset_context()
    assert engine.resets == 1


def test_grammar_override(engine):
    seen = []
    engine.create_chat_completion = lambda **kw: seen.append(kw) or {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}
    monkey_settings = settings
    monkey_settings.json_grammar = True
    asyncio.run(le.chat([{"role": "user", "content": "j"}], json_mode=True))
    asyncio.run(le.chat([{"role": "user", "content": "j"}], json_mode=True, use_grammar=False))
    assert "response_format" in seen[0] and "response_format" not in seen[1]


# ---------- API ----------

@pytest.fixture
def client():
    from server.app import app as server_app
    with TestClient(server_app) as c:
        yield c


def test_latency_endpoint(client):
    for t in (1, 2, 3):
        _s("chat", total_s=t)
    _s("stream", ttft_s=0.5, total_s=4, gen_s=3.5, completion_tokens=70)
    r = client.get("/metrics/latency").json()
    assert set(r["summary"]) == {"chat", "stream"} and r["summary"]["chat"]["count"] == 3
    assert r["summary"]["stream"]["ttft_s_mean"] == 0.5 and len(r["recent"]) == 4 and "config" in r
    only = client.get("/metrics/latency?kind=stream&limit=1").json()
    assert list(only["summary"]) == ["stream"] and len(only["recent"]) == 1 and only["recent"][0]["kind"] == "stream"
    assert client.get("/metrics/latency?limit=0").json()["recent"] == []


def test_latency_csv_and_reset_endpoints(client):
    _s("chat")
    r = client.get("/metrics/latency.csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv") and r.text.count("\n") == 2
    assert client.post("/metrics/reset").json() == {"status": "cleared"}
    assert client.get("/metrics/latency").json()["summary"] == {}


def test_report_reply_shows_how_long_it_took(client):
    from core.report_intent import format_report_reply
    base = {"format": "pdf", "findings_count": 2, "overall_risk_rating": "High", "download_url": "/report/download/x.pdf",
            "engagement": {"client_name": "A", "engagement_name": "B"}}
    assert "Generated in" not in format_report_reply(base, False)
    with_latency = format_report_reply({**base, "latency": {"text": "42.1 s (7 model calls, 31.2 tok/s)"}}, False)
    assert "- Generated in 42.1 s (7 model calls, 31.2 tok/s)" in with_latency


def test_triage_records_its_own_timing(client):
    from core.agent import triage as T
    r = asyncio.run(T.triage("vssadmin delete shadows executed on FS01", use_llm=False))
    assert r.latency_ms > 0 and "total time:" in T.to_markdown(r)
    assert metrics.recorder.recent(1, "triage")[0].kind == "triage"


# ---------- benchmark script ----------

def test_benchmark_script_measures_and_reports(engine, monkeypatch, tmp_path, capsys):
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    spec = importlib.util.spec_from_file_location("bench_latency", os.path.join(root, "scripts", "bench_latency.py"))
    bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)
    engine.text, engine.delay = "alpha beta gamma delta epsilon", 0.01
    monkeypatch.setattr("engine._resolve", lambda: "llama")
    out = asyncio.run(bench.bench(runs=3, label="unit"))
    assert out["label"] == "unit" and set(out["results"]) == {"short prompt", "long prompt (~1.5k tokens)"}
    short, long_ = out["results"]["short prompt"], out["results"]["long prompt (~1.5k tokens)"]
    assert short["runs"] == long_["runs"] == 3                          # warm-up excluded
    assert short["decode_tps"][0] > 0 and short["ttft_s"][0] >= 0 and long_["prompt_tokens"] > short["prompt_tokens"]
    assert short["config"]["backend"] == "vulkan"
