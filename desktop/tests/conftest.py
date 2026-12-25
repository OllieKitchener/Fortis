"""
Sets environment variables BEFORE the app package is imported anywhere, since
app/config.py reads them at module-import time. This lets the full backend
(FastAPI routes, SQLite store, Chroma vector store, ingestion, report
rendering) run in tests with no GPU, no Ollama, and no network access to
Hugging Face:

- EMBEDDING_BACKEND=hash-stub: deterministic offline pseudo-embeddings
  (see app/embeddings.py) instead of downloading sentence-transformers
  weights. Not semantically meaningful, but exercises the full Chroma
  add/query code path.
- RAG_LEVEL=standard / RERANK_BACKEND=none: the standard tier exercises the
  hybrid BM25 path (hash-stub embeddings are not semantically meaningful,
  but BM25 keyword scoring is) and RERANK_BACKEND=none keeps the
  cross-encoder reranker offline.
- HIERARCHICAL_THRESHOLD_TOKENS / MAP_BATCH_TOKENS are set low so tests can
  trigger the map-reduce analysis path with small fixtures instead of
  needing genuinely huge documents.
- The LLM itself (core.llm.chat) is monkeypatched per-test in
  test_integration.py, not stubbed here, since different tests need
  different canned responses.
"""
import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="fortis-test-")

os.environ["EMBEDDING_BACKEND"] = "hash-stub"
# Everything persistent (saved model selection, models dir, intel cache, metrics...) goes under the temp dir.
# Before this, test_tiers_roles.py wrote a fake temp-folder model into the REAL %APPDATA%/Fortis/models/active_model.json
# on every run of the setup self-test, which is why the app "forgot" the user's model.
os.environ["FORTIS_DATA_DIR"] = _tmp
os.environ["FORTIS_MODELS_DIR"] = os.path.join(_tmp, "models")
os.environ["DB_PATH"] = os.path.join(_tmp, "engagements.sqlite3")
os.environ["CHROMA_PERSIST_DIR"] = os.path.join(_tmp, "chroma")
os.environ["UPLOAD_DIR"] = os.path.join(_tmp, "uploads")
os.environ["REPORT_DIR"] = os.path.join(_tmp, "reports")
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:1"  # deliberately unreachable
os.environ["HIERARCHICAL_THRESHOLD_TOKENS"] = "200"
os.environ["MAP_BATCH_TOKENS"] = "80"
os.environ["RAG_LEVEL"] = "standard"
os.environ["RERANK_BACKEND"] = "none"

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_intel(monkeypatch, tmp_path):
    """Threat-intel tests (and every other test) must never touch the network
    or the real data directory: no downloads, a private cache dir, clean state."""
    from core.config import settings
    from core.intel import kev
    monkeypatch.setattr(settings, "intel_dir", str(tmp_path / "intel"))
    monkeypatch.setattr(settings, "intel_online", False)
    monkeypatch.setattr(settings, "nvd_lookup", False)
    monkeypatch.setattr(settings, "intel_enabled", True)
    kev._state.update(catalogue=None, last_fail=0.0)
    yield


@pytest.fixture(autouse=True)
def _isolated_model_state(monkeypatch, tmp_path):
    """Every test gets its own saved-model file and models dir, so one test's 'last good GPU settings'
    or selection can never leak into the next."""
    from core.config import settings
    import engine.model_manager as mm
    models = tmp_path / "models_state"
    models.mkdir()
    monkeypatch.setattr(settings, "models_dir", str(models))
    monkeypatch.setattr(mm, "_STATE_FILE", str(models / "active_model.json"))
    yield


@pytest.fixture(autouse=True)
def _model_is_present_by_default(monkeypatch):
    """The report/chat tests mock the model call itself, and expect the 'no model loaded' stub gate to be
    OFF. They used to get that by accident, from a fake model that an earlier test had saved as the selection
    in the real data dir. State it explicitly instead; tests that exercise the gate patch it back to True."""
    import core.report_intent as ri
    monkeypatch.setattr(ri, "is_stub_backend", lambda: False)
    try:                       # the desktop orchestrator imported the function by name, so patch its reference too
        import server.orchestration as orch
        monkeypatch.setattr(orch, "is_stub_backend", lambda: False)
    except Exception:
        pass
    yield


@pytest.fixture(autouse=True)
def _isolated_metrics(monkeypatch, tmp_path):
    """Latency samples and failure diagnostics go to the test's own temp dir; the recorder starts empty."""
    from core.config import settings
    from core import metrics
    monkeypatch.setattr(settings, "metrics_dir", str(tmp_path / "metrics"))
    monkeypatch.setattr(settings, "diagnostics_dir", str(tmp_path / "diagnostics"))
    metrics.recorder._loaded_from = None
    metrics.recorder._samples.clear()
    yield
    metrics.recorder._loaded_from = None
    metrics.recorder._samples.clear()
