"""Enrichment output: markdown, LLM grounding, intent detection, STIX/CSV exports, NVD and the report section."""
import csv
import io
import json
import os
import re

import pytest

from core.config import settings
from core.intel import enrich, kev, nvd
from core.intel.kev import KevCatalogue

KEV_ENTRY = {"name": "Apache Log4j2 Remote Code Execution", "vendor": "Apache", "product": "Log4j2",
             "due": "2021-12-24", "ransomware": "Known", "added": "2021-12-10"}


@pytest.fixture
def full_catalogue(monkeypatch):
    cat = KevCatalogue({"CVE-2021-44228": KEV_ENTRY}, "cache", "2026-12-17 10:00 UTC")
    monkeypatch.setattr(kev, "load", lambda *a, **k: cat)
    return cat


TEXT = ("Beacon from 10.0.0.5 to 8.8.4.4 via hxxp://evil[.]example[.]net/a ; mail bob[@]bad[.]ru ; "
        "sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 ; CVE-2021-44228 CVE-2099-1111")


# ---------- markdown ----------

def test_markdown_is_defanged_and_explains_scope(full_catalogue):
    md = enrich.to_markdown(enrich.analyse(TEXT, source="alert.txt"), "from the text you sent")
    assert "hxxp://evil[.]example[.]net/a" in md and "bob[@]bad[.]ru" in md
    assert "http://evil.example.net" not in md                       # never emit a clickable URL
    assert "| internal |" in md and "| public |" in md and "alert.txt" in md
    assert "**YES - actively exploited**" in md and "Not listed" in md
    assert "ransomware use: Known" in md and "remediation due 2021-12-24" in md


def test_markdown_escapes_table_breaking_characters():
    assert enrich._md("a|b`c\nd") == "a\\|b'c d"


def test_markdown_for_empty_result():
    assert "No indicators or CVEs were found" in enrich.to_markdown(enrich.analyse("nothing here"), "x")


# ---------- grounding block for the model ----------

def test_grounding_block_is_authoritative_and_defanged(full_catalogue):
    block = enrich.grounding_for_text(TEXT)
    assert block.startswith("=== Threat intelligence")
    assert "CVE-2021-44228: IN CISA KEV" in block and "ransomware use: Known" in block
    assert "CVE-2099-1111: NOT in the CISA KEV catalogue" in block
    assert "10[.]0[.]0[.]5" in block and "internal address - not a routable internet indicator" in block
    assert "http://" not in block


def test_grounding_says_unknown_when_only_the_seed_is_available():
    block = enrich.grounding_for_text("is CVE-2099-1111 exploited?")
    assert "KEV status UNKNOWN" in block and "NOT in the CISA KEV" not in block


def test_grounding_empty_when_nothing_to_ground_or_disabled(monkeypatch):
    assert enrich.grounding_for_text("how do I harden SSH?") == ""
    monkeypatch.setattr(settings, "intel_enabled", False)
    assert enrich.grounding_for_text("CVE-2021-44228") == ""


def test_grounding_never_breaks_a_chat_turn(monkeypatch):
    monkeypatch.setattr(enrich, "analyse", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert enrich.grounding_for_text("CVE-2021-44228") == ""


def test_grounding_rule_tells_the_model_not_to_invent():
    assert "authoritative" in enrich.GROUNDING_RULE and "never invent" in enrich.GROUNDING_RULE.lower()


# ---------- intent detection ----------

@pytest.mark.parametrize("text,kind", [
    ("extract the IOCs from this alert", "iocs"),
    ("can you list the indicators of compromise", "iocs"),
    ("Give me an IOC list", "iocs"),
    ("export a STIX bundle", "iocs"),
    ("is CVE-2021-44228 in the KEV catalogue?", "cves"),
    ("is CVE-2024-3400 actively exploited in the wild", "cves"),
    ("check these CVEs for me", "cves"),
])
def test_intel_intent_positive(text, kind):
    assert enrich.detect_intel_request(text) == kind


@pytest.mark.parametrize("text", [
    "what is an IOC?",
    "explain indicators of compromise to a new analyst",
    "how do I harden SSH?",
    "tell me about CVE-2021-44228",             # conceptual: goes to the model, which is grounded instead
    "generate a report of this conversation",
    "",
])
def test_intel_intent_negative(text):
    assert enrich.detect_intel_request(text) is None


# ---------- exports ----------

def test_csv_export(full_catalogue):
    rows = list(csv.DictReader(io.StringIO(enrich.to_csv(enrich.analyse(TEXT, source="a.txt")))))
    assert rows[0].keys() == {"type", "value", "defanged", "scope", "count", "sources"}
    assert {"url", "domain", "ipv4", "email", "sha256", "cve"} <= {r["type"] for r in rows}
    cve = next(r for r in rows if r["value"] == "CVE-2021-44228")
    assert cve["scope"] == "kev" and next(r for r in rows if r["value"] == "10.0.0.5")["scope"] == "internal"


def test_stix_bundle_structure_and_filtering(full_catalogue):
    bundle = enrich.to_stix(enrich.analyse(TEXT, source="a.txt"))
    assert bundle["type"] == "bundle" and re.fullmatch(r"bundle--[0-9a-f-]{36}", bundle["id"])
    patterns = {o["pattern"] for o in bundle["objects"]}
    assert "[ipv4-addr:value = '8.8.4.4']" in patterns
    assert "[domain-name:value = 'evil.example.net']" in patterns
    assert "[url:value = 'http://evil.example.net/a']" in patterns
    assert "[email-addr:value = 'bob@bad.ru']" in patterns
    assert "[file:hashes.'SHA-256' = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855']" in patterns
    assert not any("10.0.0.5" in p for p in patterns)                 # internal addresses are not indicators
    assert not any("CVE" in p for p in patterns)                      # CVEs are vulnerabilities, not indicators
    for o in bundle["objects"]:
        assert o["type"] == "indicator" and o["spec_version"] == "2.1" and o["pattern_type"] == "stix"
        assert o["indicator_types"] == ["unknown"]                    # extraction is not a verdict
        assert re.fullmatch(r"indicator--[0-9a-f-]{36}", o["id"]) and o["created"].endswith("Z")
        assert "not independently verified" in o["description"]
    json.dumps(bundle)                                                 # serialisable


def test_stix_ids_are_stable_across_exports():
    a = {o["id"] for o in enrich.to_stix(enrich.analyse("8.8.4.4"))["objects"]}
    b = {o["id"] for o in enrich.to_stix(enrich.analyse("see 8.8.4.4"))["objects"]}
    assert a == b                                                      # re-importing does not create duplicates


def test_stix_pattern_escapes_quotes():
    ioc = enrich.ioc_mod.IOC("url", "http://x.example/a'b")
    assert enrich._stix_pattern(ioc) == "[url:value = 'http://x.example/a\\'b']"


# ---------- NVD (optional, off by default) ----------

NVD_RESPONSE = {"vulnerabilities": [{"cve": {
    "id": "CVE-2021-44228", "published": "2021-12-10T10:15:09.143",
    "descriptions": [{"lang": "es", "value": "x"}, {"lang": "en", "value": "Apache Log4j2 JNDI features do not protect against attacker controlled LDAP."}],
    "metrics": {"cvssMetricV31": [{"cvssData": {"baseScore": 10.0, "baseSeverity": "CRITICAL"}}]}}}]}


def test_nvd_parse():
    rec = nvd.parse(NVD_RESPONSE)
    assert rec["cvss"] == 10.0 and rec["severity"] == "CRITICAL" and rec["description"].startswith("Apache Log4j2")
    assert nvd.parse({"vulnerabilities": []}) is None
    v2 = {"vulnerabilities": [{"cve": {"descriptions": [], "metrics": {"cvssMetricV2": [
        {"cvssData": {"baseScore": 7.5}, "baseSeverity": "HIGH"}]}}}]}
    assert nvd.parse(v2)["cvss"] == 7.5 and nvd.parse(v2)["severity"] == "HIGH"


def test_nvd_off_by_default_sends_nothing(monkeypatch):
    monkeypatch.setattr(nvd, "_fetch", lambda *a, **k: pytest.fail("NVD must not be contacted when disabled"))
    assert nvd.lookup(["CVE-2021-44228"]) == {}
    assert all(c.nvd is None for c in enrich.analyse("CVE-2021-44228").cves)


def test_nvd_lookup_caches_and_limits_requests(monkeypatch):
    calls = []
    monkeypatch.setattr(settings, "nvd_lookup", True)
    monkeypatch.setattr(settings, "intel_online", True)
    monkeypatch.setattr(settings, "nvd_api_key", "")
    monkeypatch.setattr(nvd.time, "sleep", lambda s: None)
    monkeypatch.setattr(nvd, "_fetch", lambda cve, timeout=8: calls.append(cve) or NVD_RESPONSE)
    ids = [f"CVE-2021-{n}" for n in range(1000, 1006)]
    out = nvd.lookup(ids)
    assert len(calls) == 3 and len(out) == 3                           # public rate limit: only a few per call
    nvd.lookup(ids[:3])
    assert len(calls) == 3                                             # served from the cache


def test_nvd_failure_is_not_fatal(monkeypatch):
    monkeypatch.setattr(settings, "nvd_lookup", True)
    monkeypatch.setattr(settings, "intel_online", True)
    monkeypatch.setattr(nvd.time, "sleep", lambda s: None)
    monkeypatch.setattr(nvd, "_fetch", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    assert nvd.lookup(["CVE-2021-44228"]) == {}


# ---------- report section ----------

def test_report_section_from_scan(monkeypatch, full_catalogue):
    monkeypatch.setattr(enrich, "scan_engagement", lambda eid: enrich.analyse(TEXT, source="alert.txt"))
    ti = enrich.build_report_section("eng")
    assert [h.cve_id for h in ti.kev_hits] == ["CVE-2021-44228"] and ti.cves_checked == 2
    assert ti.ioc_counts == {"url": 1, "domain": 2, "ipv4": 1, "email": 1, "sha256": 1}   # public only: 10.0.0.5 excluded
    assert all("[.]" in n or "[@]" in n or len(n) == 64 for n in ti.notable_iocs)
    assert "CISA KEV" in ti.catalogue_note


def test_report_section_none_when_nothing_found(monkeypatch):
    monkeypatch.setattr(enrich, "scan_engagement", lambda eid: enrich.analyse("no indicators"))
    assert enrich.build_report_section("eng") is None


def test_report_section_disabled(monkeypatch):
    monkeypatch.setattr(settings, "intel_enabled", False)
    assert enrich.build_report_section("eng") is None


# ---------- renderers ----------

def _report(with_intel):
    from core.reports.schema import SecurityReport, Finding, ThreatIntelSection, KevHit
    ti = ThreatIntelSection(
        kev_hits=[KevHit(cve_id="CVE-2021-44228", name="Apache Log4j2 RCE", ransomware="Known", due_date="2021-12-24")],
        cves_checked=2, ioc_counts={"ipv4": 2}, notable_iocs=["8[.]8[.]4[.]4"],
        catalogue_note="CISA KEV local cache (1 entries)") if with_intel else None
    return SecurityReport(
        title="T", client_context="c", scope="s", executive_summary="e",
        findings=[Finding(title="F", severity="High", description="d", evidence="e", remediation="r")],
        overall_risk_rating="High", recommendations_summary=["r"], diagram=None, threat_intel=ti)


def test_docx_renders_section_only_when_present(tmp_path):
    from docx import Document
    from core.reports.docx_report import render_docx
    with_ti = "\n".join(p.text for p in Document(render_docx(_report(True), str(tmp_path / "a.docx"))).paragraphs)
    without = "\n".join(p.text for p in Document(render_docx(_report(False), str(tmp_path / "b.docx"))).paragraphs)
    assert "Threat Intelligence Enrichment" in with_ti and "CVE-2021-44228" in with_ti and "ransomware use: Known" in with_ti
    assert "Threat Intelligence" not in without


def test_pdf_renders_section_only_when_present(tmp_path):
    import fitz
    from core.reports.pdf_report import render_pdf
    def text(path):
        return "".join(p.get_text() for p in fitz.open(path))
    with_ti = text(render_pdf(_report(True), str(tmp_path / "a.pdf")))
    without = text(render_pdf(_report(False), str(tmp_path / "b.pdf")))
    assert "Threat Intelligence Enrichment" in with_ti and "CVE-2021-44228" in with_ti
    assert "Threat Intelligence" not in without


def test_pptx_renders_section_only_when_present(tmp_path):
    from pptx import Presentation
    from core.reports.pptx_report import render_pptx
    def text(path):
        return "\n".join(sh.text_frame.text for s in Presentation(path).slides for sh in s.shapes if sh.has_text_frame)
    with_ti = text(render_pptx(_report(True), str(tmp_path / "a.pptx")))
    without = text(render_pptx(_report(False), str(tmp_path / "b.pptx")))
    assert "Threat Intelligence Enrichment" in with_ti and "CVE-2021-44228" in with_ti
    assert "Threat Intelligence" not in without


def test_report_text_escapes_in_pdf(tmp_path):
    """Vendor names with markup characters must not break PDF generation."""
    import fitz
    from core.reports.pdf_report import render_pdf
    r = _report(True)
    r.threat_intel.kev_hits[0].name = "R&D <Gateway> overflow"
    assert "R&D" in "".join(p.get_text() for p in fitz.open(render_pdf(r, str(tmp_path / "x.pdf"))))
