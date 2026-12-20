"""Threat intel through the real HTTP API and chat endpoints (no model involved)."""
import json

import pytest
from fastapi.testclient import TestClient

from core import rag
from core.config import settings
from core.intel import enrich, kev
from core.intel.kev import KevCatalogue

DOC = ("Incident notes\nBeacon to hxxp://evil[.]example[.]net/a from 10.0.0.5 and 8.8.4.4.\n"
       "Phish from bob[@]bad[.]ru. Exploit used CVE-2021-44228 and CVE-2099-1111.\n"
       "Dropper sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\n")

KEV_ENTRY = {"name": "Apache Log4j2 Remote Code Execution", "vendor": "Apache", "product": "Log4j2",
             "due": "2021-12-24", "ransomware": "Known", "added": "2021-12-10"}


@pytest.fixture
def client():
    from server.app import app as server_app
    with TestClient(server_app) as c:
        yield c


@pytest.fixture
def engagement(client):
    eng = client.post("/engagements", json={"client_name": "IntelCo", "engagement_name": "Main"}).json()
    r = client.post("/upload", data={"engagement_id": eng["id"]}, files={"file": ("notes.txt", DOC.encode())})
    assert r.status_code == 200
    return eng["id"]


@pytest.fixture
def full_catalogue(monkeypatch):
    cat = KevCatalogue({"CVE-2021-44228": KEV_ENTRY}, "cache", "2026-12-17 10:00 UTC")
    monkeypatch.setattr(kev, "load", lambda *a, **k: cat)
    return cat


@pytest.fixture
def no_model(monkeypatch):
    """Any call into the LLM fails the test: intel replies must be deterministic."""
    def boom(*a, **k):
        raise AssertionError("the model must not be called for a deterministic intel reply")
    monkeypatch.setattr("core.routers.chat.chat", boom)
    monkeypatch.setattr("core.routers.chat.chat_stream", boom)


# ---------- API ----------

def test_extract_endpoint(client, full_catalogue):
    r = client.post("/intel/extract", json={"text": DOC}).json()
    assert {i["type"] for i in r["iocs"]} >= {"url", "domain", "ipv4", "email", "sha256"}
    assert next(i for i in r["iocs"] if i["value"] == "10.0.0.5")["scope"] == "internal"
    by = {c["id"]: c["status"] for c in r["cves"]}
    assert by == {"CVE-2021-44228": "in_kev", "CVE-2099-1111": "not_in_kev"}
    assert r["catalogue"]["complete"] is True


def test_engagement_scan_attributes_sources(client, engagement, full_catalogue):
    r = client.get(f"/intel/engagement/{engagement}").json()
    ip = next(i for i in r["iocs"] if i["value"] == "8.8.4.4")
    assert ip["sources"] == ["notes.txt"] and ip["scope"] == "public"


def test_csv_and_stix_exports(client, engagement, full_catalogue):
    csv_resp = client.get(f"/intel/engagement/{engagement}/csv")
    assert csv_resp.status_code == 200 and csv_resp.text.splitlines()[0] == "type,value,defanged,scope,count,sources"
    stix = client.get(f"/intel/engagement/{engagement}/stix").json()
    assert stix["type"] == "bundle" and stix["objects"]
    assert all("10.0.0.5" not in o["pattern"] for o in stix["objects"])


def test_unknown_engagement_is_404(client):
    for path in ("", "/csv", "/stix"):
        assert client.get(f"/intel/engagement/nope{path}").status_code == 404


def test_status_and_refresh(client, monkeypatch):
    assert client.get("/intel/status").json()["source"] == "seed"
    cat = KevCatalogue({"CVE-2021-44228": KEV_ENTRY}, "live", "2026-12-18 09:00 UTC")
    seen = []

    def fake_load(force_refresh=False):
        seen.append(force_refresh)
        return cat

    monkeypatch.setattr(kev, "load", fake_load)
    r = client.post("/intel/refresh").json()
    assert r["source"] == "live" and r["complete"] is True and seen == [True]


# ---------- chat: deterministic replies ----------

def test_chat_extracts_iocs_from_uploaded_documents(client, engagement, full_catalogue, no_model):
    r = client.post("/chat", json={"engagement_id": engagement, "message": "extract the IOCs please"}).json()
    reply = r["reply"]
    assert "Threat intelligence - from the uploaded documents" in reply
    assert "8[.]8[.]4[.]4" in reply and "hxxp://evil[.]example[.]net/a" in reply
    assert "**YES - actively exploited**" in reply


def test_chat_prefers_pasted_text_over_documents(client, engagement, no_model):
    msg = "list the indicators of compromise in: beacon to 203.0.113.77 and evil2[.]example[.]com"
    reply = client.post("/chat", json={"engagement_id": engagement, "message": msg}).json()["reply"]
    assert "from the text you sent" in reply and "203[.]0[.]113[.]77" in reply
    assert "8[.]8[.]4[.]4" not in reply                              # the document was not mixed in


def test_chat_stream_endpoint_same_behaviour_and_persists(client, engagement, full_catalogue, no_model):
    from core import store
    r = client.post("/chat/stream", json={"engagement_id": engagement, "message": "is CVE-2021-44228 in the KEV catalogue?"})
    assert r.status_code == 200 and "**YES - actively exploited**" in r.text
    history = store.get_chat_history(engagement)
    assert [m["role"] for m in history[-2:]] == ["user", "assistant"]    # (uploads add their own earlier notes)
    assert history[-2]["content"].startswith("is CVE-2021-44228")
    assert "YES - actively exploited" in history[-1]["content"]


def test_chat_no_iocs_anywhere_gives_helpful_reply(client, no_model):
    eng = client.post("/engagements", json={"client_name": "IntelCo", "engagement_name": "NoIocs"}).json()
    reply = client.post("/chat", json={"engagement_id": eng["id"], "message": "extract the IOCs"}).json()["reply"]
    assert "found no indicators" in reply


def test_conceptual_question_is_not_hijacked(client, engagement, monkeypatch):
    """'what is an IOC?' must go to the model, not the extractor."""
    async def fake_chat(messages, **kw):
        return "An IOC is an artefact observed on a network."
    monkeypatch.setattr("core.routers.chat.chat", fake_chat)
    reply = client.post("/chat", json={"engagement_id": engagement, "message": "what is an IOC?"}).json()["reply"]
    assert reply == "An IOC is an artefact observed on a network."


def test_intel_can_be_disabled(client, engagement, monkeypatch):
    monkeypatch.setattr(settings, "intel_enabled", False)
    async def fake_chat(messages, **kw):
        return "model answer"
    monkeypatch.setattr("core.routers.chat.chat", fake_chat)
    assert client.post("/chat", json={"engagement_id": engagement, "message": "extract the IOCs"}).json()["reply"] == "model answer"


# ---------- grounding of normal model answers ----------

def test_cve_question_is_grounded_before_the_model_sees_it(client, engagement, full_catalogue):
    msgs = rag.build_chat_messages(engagement, "Should we worry about CVE-2021-44228 on our app servers?")
    user = msgs[-1]["content"]
    assert "CVE-2021-44228: IN CISA KEV" in user and "remediation due 2021-12-24" in user
    assert user.index("Threat intelligence") < user.index("Client question")      # facts come first
    assert enrich.GROUNDING_RULE.strip() in user


def test_no_grounding_for_ordinary_questions(client, engagement):
    user = rag.build_chat_messages(engagement, "How should we harden SSH?")[-1]["content"]
    assert "Threat intelligence" not in user and "authoritative" not in user


def test_grounding_survives_prompt_trimming(client, engagement, full_catalogue, monkeypatch):
    """The window is tiny and the retrieved context huge: the KEV facts must still be there."""
    monkeypatch.setattr(settings, "n_ctx", 2600)
    monkeypatch.setattr(rag, "build_context_block", lambda eid, q: "filler " * 5000)
    user = rag.build_chat_messages(engagement, "Is CVE-2021-44228 a problem?")[-1]["content"]
    assert "CVE-2021-44228: IN CISA KEV" in user and "truncated" in user


def test_grounding_uses_the_condensed_follow_up_query(client, engagement, full_catalogue):
    """Follow-up 'is it exploited?' has no CVE in the message, but the condensed query does."""
    msgs = rag.build_chat_messages(engagement, "is it being exploited?", [], retrieval_query="Is CVE-2021-44228 being exploited?")
    assert "CVE-2021-44228: IN CISA KEV" in msgs[-1]["content"]


# ---------- end to end: a generated report carries the deterministic section ----------

REPORT_JSON = {
    "title": "Assessment", "client_context": "c", "scope": "s", "executive_summary": "e",
    "overall_risk_rating": "High", "recommendations_summary": ["Patch Log4j"],
    "findings": [{"title": "Vulnerable logging library", "severity": "High",
                  "description": "Uses Log4j2 affected by CVE-2021-44228.", "evidence": "pom.xml",
                  "source_file": "notes.txt", "framework": None, "control_id": None,
                  "remediation": "Upgrade Log4j2."}],
    "diagram": None,
}


def test_generated_report_includes_threat_intel_section(client, engagement, full_catalogue, monkeypatch):
    import core.analysis as analysis
    from docx import Document

    async def fake_chat(messages, **kw):
        return json.dumps(REPORT_JSON)

    monkeypatch.setattr(analysis, "chat", fake_chat)
    resp = client.post("/report/generate", json={"engagement_id": engagement, "format": "docx", "allow_stub": True})
    assert resp.status_code == 200, resp.text
    download = client.get(resp.json()["download_url"])
    import io
    text = "\n".join(p.text for p in Document(io.BytesIO(download.content)).paragraphs)
    assert "Threat Intelligence Enrichment" in text
    assert "CVE-2021-44228" in text and "ransomware use: Known" in text
    assert "8[.]8[.]4[.]4" in text and "10[.]0[.]0[.]5" not in text       # public indicators only, defanged


def test_report_still_generates_if_threat_intel_fails(client, engagement, monkeypatch):
    import core.analysis as analysis

    async def fake_chat(messages, **kw):
        return json.dumps(REPORT_JSON)

    monkeypatch.setattr(analysis, "chat", fake_chat)
    monkeypatch.setattr(enrich, "build_report_section", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    resp = client.post("/report/generate", json={"engagement_id": engagement, "format": "docx", "allow_stub": True})
    assert resp.status_code == 200                                        # enrichment is an add-on, never a blocker
