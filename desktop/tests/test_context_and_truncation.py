"""Context sized from VRAM, bigger report budget, and recovery from cut-off JSON."""
import asyncio
import json
import sys
import types

import pytest

import core.analysis as analysis
import engine.hardware as hw
import engine.llama_engine as le
from core.config import settings
from core.errors import GenerationTruncated


# ---------- automatic context window ----------

@pytest.fixture
def gpu(monkeypatch, tmp_path):
    """16 GB AMD card, Vulkan build, 5 GB model file."""
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"\0" * 1024)
    monkeypatch.setattr(le, "_model_size_gb", lambda p: 5.0)
    monkeypatch.setattr(hw, "can_use_gpu", lambda: True)
    monkeypatch.setattr(hw, "gpu_free_vram_gb", lambda: 14.5)
    monkeypatch.setattr(settings, "n_gpu_layers", -1)
    monkeypatch.setattr(settings, "n_ctx", 8192)
    monkeypatch.setattr(settings, "n_ctx_max", 32768)
    monkeypatch.setattr(settings, "vram_budget_gb", 0.0)
    monkeypatch.delenv("FORTIS_N_CTX", raising=False)
    le._CTX_BASE.clear()
    yield str(gguf)
    le._CTX_BASE.clear()


def test_big_gpu_grows_the_context_window(gpu):
    assert le._auto_n_ctx(gpu) == 32768          # 5 GB model + 32k KV fits well inside 14 GB


def test_vram_budget_caps_the_growth(gpu, monkeypatch):
    monkeypatch.setattr(settings, "vram_budget_gb", 8.0)
    ctx = le._auto_n_ctx(gpu)
    assert 8192 <= ctx < 32768


def test_small_gpu_keeps_the_tier_default(gpu, monkeypatch):
    monkeypatch.setattr(hw, "gpu_free_vram_gb", lambda: 5.5)   # barely fits the weights
    assert le._auto_n_ctx(gpu) == 8192


def test_cpu_only_keeps_the_tier_default(gpu, monkeypatch):
    monkeypatch.setattr(hw, "can_use_gpu", lambda: False)
    assert le._auto_n_ctx(gpu) == 8192
    monkeypatch.setattr(settings, "n_gpu_layers", 0)
    assert le._auto_n_ctx(gpu) == 8192


def test_explicit_env_wins_over_tier_and_auto(gpu, monkeypatch):
    monkeypatch.setenv("FORTIS_N_CTX", "16384")
    assert le._auto_n_ctx(gpu) == 16384


def test_max_cap_is_respected(gpu, monkeypatch):
    monkeypatch.setattr(settings, "n_ctx_max", 16384)
    assert le._auto_n_ctx(gpu) == 16384


def test_grown_context_falls_back_to_default_before_dropping_gpu_layers(monkeypatch, tmp_path):
    gguf = tmp_path / "m.gguf"; gguf.write_bytes(b"\0" * 1024)
    attempts = []

    class L:
        def __init__(self, **kw):
            attempts.append((kw["n_gpu_layers"], kw["n_ctx"]))
            if kw["n_ctx"] > 8192:
                raise RuntimeError("vk::Device::allocateMemory: ErrorOutOfDeviceMemory")
        def create_chat_completion(self, **kw): return {}

    fake = types.ModuleType("llama_cpp"); fake.Llama = L
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    monkeypatch.setattr(le, "current_model_path", lambda: str(gguf))
    monkeypatch.setattr(le, "_auto_gpu_layers", lambda p=None: 999)
    monkeypatch.setattr(le, "_auto_n_ctx", lambda p: 32768)
    monkeypatch.setattr(settings, "n_ctx", 8192)
    le._CTX_BASE.clear()
    saved = dict(le._STATE); le._STATE.update(model=None, path=None, error=None, offload_level=None)
    try:
        le._load_sync()
        assert attempts == [(999, 32768), (999, 8192)]   # GPU kept, only the context was reduced
        assert settings.n_ctx == 8192
    finally:
        le._STATE.clear(); le._STATE.update(saved); le._CTX_BASE.clear()


# ---------- report output budget ----------

def test_report_budget_grows_with_context(monkeypatch):
    monkeypatch.setattr(settings, "report_max_tokens", 0)
    monkeypatch.setattr(settings, "n_ctx", 8192)
    assert analysis._report_gen_tokens() == 3072
    monkeypatch.setattr(settings, "n_ctx", 32768)
    assert analysis._report_gen_tokens() == 8192
    monkeypatch.setattr(settings, "report_max_tokens", 5000)
    assert analysis._report_gen_tokens() == 5000


# ---------- recovering cut-off JSON ----------

def test_repair_drops_the_unfinished_tail():
    cut = '{"title": "T", "findings": [{"title": "A", "severity": "High"}, {"title": "B", "sev'
    data = analysis._repair_truncated_json(cut)
    assert data["title"] == "T" and data["findings"] == [{"title": "A", "severity": "High"}]


def test_repair_handles_cut_inside_a_string_and_fences():
    cut = '```json\n{"summary": "The firewall allows any to any and the admin accounts lack'
    data = analysis._repair_truncated_json(cut)
    assert data is not None and "summary" not in data or data["summary"].startswith("The firewall")


def test_repair_gives_up_on_non_json():
    assert analysis._repair_truncated_json("I cannot help with that") is None
    assert analysis._repair_truncated_json("") is None


def test_truncated_report_is_recovered_not_reported_as_malformed(monkeypatch):
    async def cut_off(messages, **kw):
        raise GenerationTruncated('{"findings": [{"title": "A"}, {"title": "B", "se', 3072)
    monkeypatch.setattr(analysis, "chat", cut_off)
    data = asyncio.run(analysis._call_json("sys", "user"))
    assert data == {"findings": [{"title": "A"}]}


def test_unrecoverable_truncation_retries_with_a_bigger_budget_then_explains(monkeypatch):
    budgets = []
    monkeypatch.setattr(settings, "n_ctx", 32768)
    monkeypatch.setattr(settings, "report_max_tokens", 0)

    async def cut_off(messages, max_tokens=None, **kw):
        budgets.append(max_tokens)
        raise GenerationTruncated("garbage that cannot be repaired", max_tokens)

    monkeypatch.setattr(analysis, "chat", cut_off)
    with pytest.raises(analysis.MalformedModelOutput, match="output limit"):
        asyncio.run(analysis._call_json("sys", "user"))
    assert len(budgets) == 2 and budgets[1] > budgets[0]


def test_engine_raises_truncation_only_in_json_mode(monkeypatch):
    class M:
        metadata = {}
        def create_chat_completion(self, **kw):
            return {"choices": [{"message": {"content": '{"a": [1, 2'}, "finish_reason": "length"}]}
    saved = dict(le._STATE)
    le._STATE.update(model=M(), path="x", error=None, think_template=False, think_toggle=False)
    monkeypatch.setattr(le, "ensure_loaded", lambda: None)
    try:
        with pytest.raises(GenerationTruncated) as e:
            asyncio.run(le.chat([{"role": "user", "content": "j"}], json_mode=True))
        assert e.value.partial == '{"a": [1, 2'
        # plain chat just returns what it got
        assert asyncio.run(le.chat([{"role": "user", "content": "j"}])) == '{"a": [1, 2'
    finally:
        le._STATE.clear(); le._STATE.update(saved)


def test_requested_reply_never_exceeds_the_window(monkeypatch):
    seen = {}
    class M:
        metadata = {}
        def create_chat_completion(self, **kw):
            seen["max_tokens"] = kw["max_tokens"]
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    saved = dict(le._STATE)
    le._STATE.update(model=M(), path="x", error=None, think_template=False, think_toggle=False)
    monkeypatch.setattr(le, "ensure_loaded", lambda: None)
    monkeypatch.setattr(settings, "n_ctx", 8192)
    try:
        asyncio.run(le.chat([{"role": "user", "content": "x" * 15000}], max_tokens=8192))
        assert seen["max_tokens"] + 15000 // 3 + 64 <= 8192
    finally:
        le._STATE.clear(); le._STATE.update(saved)
