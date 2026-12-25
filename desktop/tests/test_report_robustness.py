"""Regressions from a real session: a .jpg indexed as 190 text chunks, a report
of 'this conversation' refused, and context overflows reported as malformed JSON."""
import asyncio
import json

import pytest

from fastapi.testclient import TestClient

import core.analysis as analysis
from core import ingestion, store, vectorstore
from core.config import settings


@pytest.fixture
def client():
    from server.app import app as server_app
    with TestClient(server_app) as c:
        yield c


# ---------- uploads: images / binaries are refused, not indexed as garbage ----------

def test_jpeg_is_rejected_with_a_clear_message(tmp_path):
    f = tmp_path / "photo.jpg"
    f.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF" + bytes(range(256)) * 40)
    with pytest.raises(ValueError, match="no OCR"):
        ingestion.extract_text(str(f))


def test_binary_with_unknown_extension_is_rejected(tmp_path):
    f = tmp_path / "blob.xyz"
    f.write_bytes(b"\x00\x01\x02\x03" * 500)
    with pytest.raises(ValueError, match="binary"):
        ingestion.extract_text(str(f))


def test_plain_text_with_odd_extension_still_works(tmp_path):
    f = tmp_path / "notes.weird"
    f.write_text("password=hunter2\nPermitRootLogin yes\n")
    assert "PermitRootLogin" in ingestion.extract_text(str(f))


def test_upload_endpoint_returns_400_for_jpeg(client):
    eng = client.post("/engagements", json={"client_name": "A", "engagement_name": "B"}).json()
    r = client.post("/upload", data={"engagement_id": eng["id"]},
                    files={"file": ("pic.jpg", b"\xff\xd8\xff\xe0" + b"\x00" * 2000, "image/jpeg")})
    assert r.status_code == 400 and "can't be indexed" in r.text


# ---------- retry logic: only malformed output is retried / relabelled ----------

def test_engine_overflow_is_not_reported_as_malformed_json(monkeypatch):
    calls = []

    async def overflow(messages, **kw):
        calls.append(1)
        raise ValueError("Requested tokens (9000) exceed context window of 8192")

    monkeypatch.setattr(analysis, "chat", overflow)
    with pytest.raises(ValueError) as e:
        asyncio.run(analysis._call_json("sys", "user"))
    assert "malformed" not in str(e.value).lower()
    assert len(calls) == 1          # not retried: retrying cannot help


def test_garbage_json_gets_repair_retries_then_a_specific_error(monkeypatch):
    calls = []

    async def garbage(messages, **kw):
        calls.append(kw)
        return "not json at all"

    monkeypatch.setattr(analysis, "chat", garbage)
    with pytest.raises(analysis.MalformedModelOutput, match="malformed"):
        asyncio.run(analysis._call_json("sys", "user"))
    assert len(calls) == 3                                  # 1 normal + 2 repair retries (see test_analysis_retry.py)


# ---------- prompts are sized to the model window ----------

def test_batch_size_is_clamped_to_the_window(monkeypatch):
    monkeypatch.setattr(settings, "n_ctx", 8192)
    # slow-backend default (5600) used to overflow 8192 once the 3072-token reply is reserved
    fitted = analysis._fit_batch_tokens(5600, analysis.MAP_SYSTEM_PROMPT)
    assert fitted < 5600
    chars = fitted * 4 + len(analysis.MAP_SYSTEM_PROMPT)
    assert chars / 3 + analysis._REPORT_GEN_TOKENS < 8192      # at 3 chars/token
    monkeypatch.setattr(settings, "n_ctx", 32768)
    assert analysis._fit_batch_tokens(5600, analysis.MAP_SYSTEM_PROMPT) == 5600


def test_findings_are_trimmed_most_severe_first():
    findings = [{"severity": "Low", "title": "l" * 200}, {"severity": "Critical", "title": "c" * 200},
                {"severity": "High", "title": "h" * 200}]
    kept = json.loads(analysis._fit_findings(findings, 520))
    assert [f["severity"] for f in kept] == ["Critical", "High"]


def _valid_report():
    return {
        "title": "T", "client_context": "c", "scope": "s", "executive_summary": "e",
        "findings": [], "overall_risk_rating": "Low", "recommendations_summary": ["r"], "diagram": None,
    }


def test_large_document_never_overflows_the_window(monkeypatch, client):
    """Every prompt sent to the model for a big engagement fits n_ctx with the reply reserved."""
    # the real defaults (the test suite lowers these for speed) on a CPU backend
    monkeypatch.setattr(settings, "n_ctx", 8192)
    monkeypatch.setattr(settings, "hierarchical_threshold_tokens", 5000)
    monkeypatch.setattr(settings, "map_batch_tokens", 2800)
    monkeypatch.setattr(settings, "engine_slow_backend", True)
    eng = client.post("/engagements", json={"client_name": "A", "engagement_name": "Big"}).json()
    big = "\n\n".join(f"Section {i}. " + "The firewall allows any to any on port 22. " * 40 for i in range(120))
    r = client.post("/upload", data={"engagement_id": eng["id"]}, files={"file": ("big.txt", big.encode())})
    assert r.status_code == 200

    sent = []

    async def fake_chat(messages, **kw):
        sent.append(sum(len(m["content"]) for m in messages))
        if "batch" in messages[1]["content"][:80]:
            return json.dumps({"findings": [{"title": "x" * 150, "severity": "High", "description": "d",
                                              "recommendation": "r"}] * 8, "key_points": ["k"]})
        return json.dumps(_valid_report())

    monkeypatch.setattr(analysis, "chat", fake_chat)
    report = asyncio.run(analysis.generate_security_report(eng["id"]))
    assert report.title == "T"
    assert len(sent) > 2                                   # went through map-reduce
    limit_chars = (8192 - analysis._REPORT_GEN_TOKENS) * 3  # conservative 3 chars/token
    assert max(sent) < limit_chars, (max(sent), limit_chars)


# ---------- report of the conversation when nothing is uploaded ----------

def test_report_can_be_built_from_the_conversation(monkeypatch, client):
    eng = client.post("/engagements", json={"client_name": "A", "engagement_name": "Chat"}).json()
    store.append_chat_message(eng["id"], "user", "Our admin accounts have no MFA and share one password.")
    store.append_chat_message(eng["id"], "assistant", "That is a critical identity risk (NIST CSF PR.AA).")
    seen = {}

    async def fake_chat(messages, **kw):
        seen["user"] = messages[1]["content"]
        return json.dumps(_valid_report())

    monkeypatch.setattr(analysis, "chat", fake_chat)
    report = asyncio.run(analysis.generate_security_report(eng["id"]))
    assert report.title == "T"
    assert "no MFA" in seen["user"] and "conversation.txt" in seen["user"]


def test_nothing_to_report_keeps_the_original_message(client):
    eng = client.post("/engagements", json={"client_name": "A", "engagement_name": "Empty"}).json()
    with pytest.raises(ValueError, match="No documents have been uploaded"):
        asyncio.run(analysis.generate_security_report(eng["id"]))
