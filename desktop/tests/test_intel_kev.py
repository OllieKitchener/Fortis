"""CISA KEV catalogue: feed parsing, cache/TTL, fallback order and the 'unknown' vs 'not listed' rule."""
import json
import os
import re
import time

import pytest

from core.config import settings
from core.intel import enrich, kev

FEED = {
    "title": "CISA Catalog of Known Exploited Vulnerabilities",
    "catalogVersion": "2026.12.01",
    "count": 2,
    "vulnerabilities": [
        {"cveID": "CVE-2021-44228", "vendorProject": "Apache", "product": "Log4j2",
         "vulnerabilityName": "Apache Log4j2 Remote Code Execution Vulnerability",
         "dateAdded": "2021-12-10", "shortDescription": "d", "requiredAction": "Apply updates.",
         "dueDate": "2021-12-24", "knownRansomwareCampaignUse": "Known", "notes": "", "cwes": ["CWE-20"]},
        {"cveID": "cve-2024-3400", "vendorProject": "Palo Alto Networks", "product": "PAN-OS",
         "vulnerabilityName": "PAN-OS Command Injection", "dateAdded": "2024-04-12", "dueDate": "2024-04-19",
         "requiredAction": "x", "knownRansomwareCampaignUse": "Unknown"},
    ],
}


@pytest.fixture
def online(monkeypatch):
    """Allow 'downloads' but serve FEED from memory; count the calls."""
    calls = {"n": 0}

    def fake_fetch(url, timeout=8):
        calls["n"] += 1
        return FEED

    monkeypatch.setattr(settings, "intel_online", True)
    monkeypatch.setattr(kev, "_fetch", fake_fetch)
    return calls


def test_parse_feed_extracts_and_normalises():
    entries = kev.parse_feed(FEED)
    assert set(entries) == {"CVE-2021-44228", "CVE-2024-3400"}              # IDs upper-cased
    e = entries["CVE-2021-44228"]
    assert e["name"].startswith("Apache Log4j2") and e["vendor"] == "Apache"
    assert e["due"] == "2021-12-24" and e["ransomware"] == "Known" and e["added"] == "2021-12-10"


def test_parse_feed_tolerates_garbage():
    assert kev.parse_feed({}) == {}
    assert kev.parse_feed({"vulnerabilities": [{"nope": 1}, {"cveID": ""}]}) == {}


def test_live_download_is_cached_and_reused(online):
    first = kev.load()
    assert first.source == "live" and first.complete and len(first.entries) == 2
    assert os.path.exists(os.path.join(settings.intel_dir, "kev.json"))
    second = kev.load()
    assert second.source == "cache" and online["n"] == 1                    # no second download inside the TTL


def test_force_refresh_downloads_again(online):
    kev.load()
    kev.load(force_refresh=True)
    assert online["n"] == 2


def test_expired_cache_triggers_refresh(online, monkeypatch):
    kev.load()
    path = os.path.join(settings.intel_dir, "kev.json")
    old = time.time() - (settings.kev_ttl_hours + 1) * 3600
    os.utime(path, (old, old))
    assert kev.load().source == "live" and online["n"] == 2


def test_download_failure_falls_back_to_stale_cache(online, monkeypatch):
    kev.load()
    path = os.path.join(settings.intel_dir, "kev.json")
    old = time.time() - (settings.kev_ttl_hours + 1) * 3600
    os.utime(path, (old, old))
    monkeypatch.setattr(kev, "_fetch", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    cat = kev.load()
    assert cat.source == "stale-cache" and cat.complete and "STALE" in cat.describe()


def test_failure_without_cache_falls_back_to_seed_and_backs_off(monkeypatch):
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise OSError("no network")

    monkeypatch.setattr(settings, "intel_online", True)
    monkeypatch.setattr(kev, "_fetch", boom)
    assert kev.load().source == "seed"
    assert kev.load().source == "seed"
    assert calls["n"] == 1                                                  # 15-minute back-off: no hammering


def test_offline_mode_never_downloads(monkeypatch):
    monkeypatch.setattr(kev, "_fetch", lambda *a, **k: pytest.fail("must not download when offline"))
    assert kev.load().source == "seed"


def test_empty_feed_is_treated_as_failure(online, monkeypatch):
    monkeypatch.setattr(kev, "_fetch", lambda *a, **k: {"vulnerabilities": []})
    assert kev.load().source == "seed"


def test_corrupt_cache_is_ignored(monkeypatch):
    os.makedirs(settings.intel_dir, exist_ok=True)
    with open(os.path.join(settings.intel_dir, "kev.json"), "w") as f:
        f.write("{not json")
    assert kev.load().source == "seed"


def test_seed_file_is_valid():
    with open(kev._SEED_PATH, encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["entries"]) >= 10
    for cve, e in data["entries"].items():
        assert re.fullmatch(r"CVE-\d{4}-\d{4,7}", cve) and e["name"] and e["vendor"]
    assert "NOT the full catalogue" in data["_note"]


# ---------- the honesty rule: 'unknown' with the seed, 'not listed' only with a complete catalogue ----------

def test_seed_never_claims_a_cve_is_not_in_kev():
    result = enrich.analyse("CVE-2021-44228 and CVE-2099-12345")
    by = {c.id: c.status for c in result.cves}
    assert by == {"CVE-2021-44228": "in_kev", "CVE-2099-12345": "unknown"}
    md = enrich.to_markdown(result, "test")
    assert "not the full catalogue" in md.lower()
    assert "Unknown" in md and "not that it is safe" in md


def test_complete_catalogue_can_say_not_listed(online):
    result = enrich.analyse("CVE-2021-44228 and CVE-2099-12345")
    by = {c.id: c.status for c in result.cves}
    assert by == {"CVE-2021-44228": "in_kev", "CVE-2099-12345": "not_in_kev"}
    assert "live download" in enrich.to_markdown(result, "test")


def test_no_catalogue_load_when_no_cves(monkeypatch):
    monkeypatch.setattr(kev, "load", lambda *a, **k: pytest.fail("no CVEs, so no catalogue is needed"))
    assert enrich.analyse("just 203.0.113.9 here").cves == []
