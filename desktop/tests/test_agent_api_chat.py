"""Triage agent through the real HTTP API and chat endpoints."""
import json

import pytest
from fastapi.testclient import TestClient

from core import store
from core.config import settings

ALERT = ("vssadmin delete shadows /all /quiet executed on FILESRV01 by svc_backup. "
         "3,400 files were encrypted with the .lockbit extension.")
LOG = ("12 failed logins for administrator from 203.0.113.45 followed by a successful login on VPN-GW01\n\n"
       "Windows Update installed KB5030211 on 200 workstations successfully\n\n"
       "Defender blocked mimikatz.exe on HR-LT-07; process terminated")


@pytest.fixture
def client():
    from server.app import app as server_app
    with TestClient(server_app) as c:
        yield c


@pytest.fixture
def engagement(client):
    import uuid
    # ids are derived from the names, so every test gets its own engagement
    eng = client.post("/engagements", json={"client_name": "AgentCo", "engagement_name": uuid.uuid4().hex[:10]}).json()
    return eng["id"]


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    """Deterministic by default; individual tests opt in to a fake model."""
    monkeypatch.setattr(settings, "agent_llm", False)

    async def boom(*a, **k):
        raise AssertionError("the model must not be called in a deterministic triage")
    monkeypatch.setattr("engine.chat", boom)
    monkeypatch.setattr("core.routers.chat.chat", boom)
    monkeypatch.setattr("core.routers.chat.chat_stream", boom)


# ---------- /agent API ----------

def test_triage_endpoint_returns_the_full_verdict(client):
    r = client.post("/agent/triage", json={"text": ALERT}).json()
    assert r["severity"] == "Critical" and r["escalate"] is True and r["notify_grc"] is True
    assert {t["id"] for t in r["techniques"]} >= {"T1490", "T1486"}
    assert r["breakdown"] and all({"points", "reason"} <= set(b) for b in r["breakdown"])
    assert [s["tool"] for s in r["trace"]][:4] == ["extract_iocs", "check_kev", "map_attack", "score"]
    assert r["llm_used"] is False and "disabled" in r["llm_note"]


def test_triage_endpoint_markdown(client):
    md = client.post("/agent/triage", json={"text": ALERT, "markdown": True}).json()["markdown"]
    assert "SOC triage - **Critical**" in md and "Containment" in md


def test_use_llm_flag_overrides_the_server_default(client, monkeypatch):
    async def fake(messages, **kw):
        return json.dumps({"summary": "model says hi", "severity": "Critical"})
    monkeypatch.setattr("engine.chat", fake)
    r = client.post("/agent/triage", json={"text": ALERT, "use_llm": True}).json()
    assert r["llm_used"] is True and r["summary"] == "model says hi"


def test_queue_endpoint_ranks_alerts(client):
    r = client.post("/agent/queue", json={"text": LOG}).json()
    assert r["count"] == 3
    sev = [a["severity"] for a in r["alerts"]]
    assert sev[0] in ("High", "Critical") and sev[-1] in ("Informational", "Low")
    md = client.post("/agent/queue", json={"text": LOG, "markdown": True}).json()["markdown"]
    assert "Alert queue - 3 alert(s)" in md


def test_validation_errors(client, engagement):
    assert client.post("/agent/triage", json={"text": "   "}).status_code == 400
    assert client.post("/agent/triage", json={"text": "x" * 200_001}).status_code == 413
    assert client.post("/agent/triage", json={"text": ALERT, "engagement_id": "nope"}).status_code == 404
    assert client.post("/agent/triage", json={"text": ALERT, "engagement_id": engagement}).status_code == 200
    assert client.post("/agent/triage", json={}).status_code == 422


def test_hostile_alert_text_cannot_break_the_endpoint(client):
    nasty = "\x00\x01 <script>alert(1)</script> ${jndi:ldap://x} ' OR 1=1 -- \n" * 50 + ALERT
    r = client.post("/agent/triage", json={"text": nasty, "markdown": True})
    assert r.status_code == 200 and "Critical" in r.json()["markdown"]


# ---------- chat ----------

def test_slash_triage_in_chat(client, engagement):
    reply = client.post("/chat", json={"engagement_id": engagement, "message": "/triage " + ALERT}).json()["reply"]
    assert "SOC triage - **Critical**" in reply


def test_natural_language_triage_in_stream_endpoint_and_history(client, engagement):
    r = client.post("/chat/stream", json={"engagement_id": engagement, "message": "triage this alert: " + ALERT})
    assert r.status_code == 200 and "Critical" in r.text and "Recommended actions" in r.text
    hist = store.get_chat_history(engagement)
    assert hist[-2]["content"].startswith("triage this alert") and "SOC triage" in hist[-1]["content"]


def test_multi_alert_message_becomes_a_queue(client, engagement):
    reply = client.post("/chat", json={"engagement_id": engagement, "message": "triage these alerts:\n\n" + LOG}).json()["reply"]
    assert "Alert queue - 3 alert(s)" in reply


def test_triage_without_text_uses_the_uploaded_log(client, engagement):
    up = client.post("/upload", data={"engagement_id": engagement}, files={"file": ("alerts.log", LOG.encode())})
    assert up.status_code == 200
    reply = client.post("/chat", json={"engagement_id": engagement, "message": "triage the uploaded logs"}).json()["reply"]
    assert "Triage of the uploaded documents" in reply and "Alert queue" in reply


def test_triage_without_text_or_documents_explains_what_to_do(client):
    import uuid
    eng = client.post("/engagements", json={"client_name": "AgentCo", "engagement_name": uuid.uuid4().hex[:10]}).json()["id"]
    reply = client.post("/chat", json={"engagement_id": eng, "message": "/triage"}).json()["reply"]
    assert "Paste the alert text" in reply


def test_conceptual_questions_still_reach_the_model(client, engagement, monkeypatch):
    async def fake_chat(messages, **kw):
        return "Triage is the process of prioritising alerts."
    monkeypatch.setattr("core.routers.chat.chat", fake_chat)
    reply = client.post("/chat", json={"engagement_id": engagement, "message": "what is alert triage?"}).json()["reply"]
    assert reply == "Triage is the process of prioritising alerts."


def test_agent_can_be_switched_off(client, engagement, monkeypatch):
    monkeypatch.setattr(settings, "agent_enabled", False)

    async def fake_chat(messages, **kw):
        return "plain model answer"
    monkeypatch.setattr("core.routers.chat.chat", fake_chat)
    assert client.post("/chat", json={"engagement_id": engagement, "message": "/triage " + ALERT}).json()["reply"] == "plain model answer"


def test_triage_takes_priority_over_the_ioc_extractor(client, engagement):
    """'triage this alert' contains IOCs; the full triage (which includes them) must win."""
    reply = client.post("/chat", json={"engagement_id": engagement,
                                       "message": "triage this alert: beacon to 203.0.113.9 and 198.51.100.4, cobalt strike"}).json()["reply"]
    assert "SOC triage" in reply and "203[.]0[.]113[.]9" in reply


def test_a_short_genuine_alert_is_triaged_as_written_even_with_documents_uploaded(client, engagement):
    client.post("/upload", data={"engagement_id": engagement}, files={"file": ("alerts.log", LOG.encode())})
    reply = client.post("/chat", json={"engagement_id": engagement, "message": "/triage mimikatz.exe executed on WS1"}).json()["reply"]
    assert "SOC triage" in reply and "Alert queue" not in reply and "T1003.001" in reply
