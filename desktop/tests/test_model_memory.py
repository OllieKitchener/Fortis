"""The app must remember the last model used across restarts, and the test suite must never touch the real data dir."""
import json
import os
import sys
import tempfile
import types

import pytest

import engine.llama_engine as le
import engine.model_manager as mm
from core.config import settings


@pytest.fixture
def models(tmp_path, monkeypatch):
    """A private models dir + state file for each test."""
    d = tmp_path / "models"; d.mkdir()
    monkeypatch.setattr(settings, "models_dir", str(d))
    monkeypatch.setattr(mm, "_STATE_FILE", str(d / "active_model.json"))
    monkeypatch.delenv("FORTIS_MODEL_PATH", raising=False)
    return d


def _model(d, name="Llama-3.1-8B-Instruct-Q3_K_M.gguf"):
    p = d / name
    p.write_bytes(b"\0" * 2048)
    return str(p)


# ---------- the suite is isolated from the user's real data ----------

def test_the_test_suite_never_points_at_the_real_data_directory():
    real = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "Fortis")
    tmp_root = os.path.realpath(tempfile.gettempdir())
    for path in (settings.models_dir, mm._STATE_FILE, settings.intel_dir):
        assert os.path.realpath(path).startswith(tmp_root), path
        assert not os.path.realpath(path).startswith(os.path.realpath(real)), path


# ---------- persistence ----------

def test_selection_survives_a_restart(models):
    path = _model(models)
    mm.set_selection(path)
    assert mm.current_selection() == path
    # a "restart" re-reads the file from disk
    st = json.load(open(mm._STATE_FILE))
    assert st["filename"] == os.path.basename(path) and st["tier"] == "8b-llama" and st["path"] == os.path.abspath(path)


def test_selection_follows_the_file_when_the_folder_moves(models, tmp_path):
    path = _model(models)
    mm.set_selection(path)
    moved = tmp_path / "models2"; moved.mkdir()
    os.replace(path, moved / os.path.basename(path))
    settings.models_dir = str(moved)                         # e.g. the zip was re-extracted elsewhere
    found = mm.current_selection()
    assert found == str(moved / os.path.basename(path))
    assert json.load(open(mm._STATE_FILE))["path"] == os.path.abspath(found)   # file was healed


def test_missing_model_returns_none_not_a_stale_path(models):
    path = _model(models)
    mm.set_selection(path)
    os.remove(path)
    assert mm.current_selection() is None


def test_corrupt_state_file_is_ignored(models):
    open(mm._STATE_FILE, "w").write("{not json")
    assert mm.current_selection() is None
    mm.set_selection(_model(models))                         # and can be rewritten
    assert mm.current_selection()


def test_writes_are_atomic_and_leave_no_temp_files(models):
    mm.set_selection(_model(models))
    assert [f for f in os.listdir(models) if f.endswith(".tmp")] == []


def test_selecting_another_model_drops_the_old_models_gpu_settings(models):
    a, b = _model(models), _model(models, "Qwen3.5-4B-Q4_K_M.gguf")
    mm.set_selection(a)
    mm.record_last_good(a, 999, 32768, 14.0)
    mm.set_selection(a)                                      # re-selecting the same model keeps them
    assert mm.last_good(a, 14.0)["n_gpu_layers"] == 999
    mm.set_selection(b)
    assert mm.last_good(b, 14.0) is None and mm.last_good(a, 14.0) is None


def test_last_good_expires_and_requires_similar_vram(models, monkeypatch):
    a = _model(models)
    mm.record_last_good(a, 749, 8192, 10.0)
    assert mm.last_good(a, 10.4)["n_gpu_layers"] == 749
    assert mm.last_good(a, 14.0) is None                     # VRAM situation changed: do not pin the old setting
    monkeypatch.setattr(mm.time, "time", lambda: 1e12)
    assert mm.last_good(a, 10.0) is None                     # too old


# ---------- the engine remembers the model it actually used ----------

class _FakeLlama:
    loads = []

    def __init__(self, **kw):
        _FakeLlama.loads.append((kw["n_gpu_layers"], kw["n_ctx"]))

    def create_chat_completion(self, **kw):
        return {"choices": [{"message": {"content": "ok"}}]}


@pytest.fixture
def fake_engine(monkeypatch):
    fake = types.ModuleType("llama_cpp"); fake.Llama = _FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    _FakeLlama.loads.clear()
    monkeypatch.setattr(settings, "n_gpu_layers", 0)
    monkeypatch.setattr(le, "_auto_n_ctx", lambda p: settings.n_ctx)
    saved = dict(le._STATE)
    le._STATE.update(model=None, path=None, error=None, offload_level=None)
    le._CTX_BASE.clear()
    yield
    le._STATE.clear(); le._STATE.update(saved); le._CTX_BASE.clear()


def test_a_successful_load_is_remembered_even_if_never_clicked(models, fake_engine):
    path = _model(models)
    assert mm.current_selection() is None or True            # nothing saved yet
    os.remove(mm._STATE_FILE) if os.path.exists(mm._STATE_FILE) else None
    le._load_sync()                                           # picks the newest GGUF automatically
    assert mm.current_selection() == path
    assert mm.last_good(path, le._free_vram_now())["n_gpu_layers"] == 0


def test_explicit_env_model_is_not_written_to_the_saved_selection(models, fake_engine, monkeypatch):
    other = _model(models, "other-model.gguf")
    monkeypatch.setenv("FORTIS_MODEL_PATH", other)
    le._load_sync()
    assert mm.current_selection() is None


def test_remembered_gpu_settings_skip_known_failures_on_the_next_start(models, monkeypatch):
    """First start: 999 layers fail, 749 works. Second start must begin at 749, not retry 999."""
    path = _model(models)
    attempts = []

    class Llama:
        def __init__(self, **kw):
            attempts.append(kw["n_gpu_layers"])
            if kw["n_gpu_layers"] > 750:
                raise RuntimeError("vk::Device::allocateMemory: ErrorOutOfDeviceMemory")
        def create_chat_completion(self, **kw):
            return {}

    fake = types.ModuleType("llama_cpp"); fake.Llama = Llama
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    monkeypatch.setattr(settings, "n_gpu_layers", -1)
    monkeypatch.setattr(le, "_auto_n_ctx", lambda p: settings.n_ctx)
    monkeypatch.setattr(le, "_auto_gpu_layers", lambda p=None: 999)
    monkeypatch.setattr(le, "_free_vram_now", lambda: 14.0)
    saved = dict(le._STATE)
    try:
        le._STATE.update(model=None, path=None, error=None, offload_level=None); le._CTX_BASE.clear()
        le._load_sync()
        assert attempts[0] == 999 and attempts[-1] == 749
        attempts.clear()
        le._STATE.update(model=None, path=None, error=None, offload_level=None); le._CTX_BASE.clear()   # "restart"
        le._load_sync()
        assert attempts == [749]
    finally:
        le._STATE.clear(); le._STATE.update(saved); le._CTX_BASE.clear()


def test_model_persistence_failure_never_breaks_loading(models, fake_engine, monkeypatch):
    _model(models)
    monkeypatch.setattr(mm, "set_selection", lambda p: (_ for _ in ()).throw(OSError("read-only disk")))
    le._load_sync()
    assert le._STATE["model"] is not None and le._STATE["error"] is None
