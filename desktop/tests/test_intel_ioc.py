"""IOC extraction: correctness, false-positive control and the quality bar on the labelled dataset."""
import importlib.util
import os

import pytest

from core.intel import ioc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _kinds(text):
    out = {}
    for i in ioc.extract(text):
        out.setdefault(i.type, []).append(i.value)
    return out


def test_refang_and_defang():
    assert ioc.refang("hxxps://evil[.]com/a bob[@]x[.]org 1[.]2[.]3[.]4 evil dot com") == \
        "https://evil.com/a bob@x.org 1.2.3.4 evil.com"
    assert ioc.defang("ipv4", "203.0.113.5") == "203[.]0[.]113[.]5"
    assert ioc.defang("url", "https://evil.com/a.b") == "hxxps://evil[.]com/a.b"      # only the host is defanged
    assert ioc.defang("email", "a.b@c.org") == "a[.]b[@]c[.]org"
    assert ioc.defang("sha256", "ab" * 32) == "ab" * 32


def test_ip_scope_classification():
    by = {i.value: i.scope for i in ioc.extract("10.1.1.1 192.168.0.4 127.0.0.1 169.254.1.1 203.0.113.5 8.8.8.8")}
    assert by == {"10.1.1.1": "internal", "192.168.0.4": "internal", "127.0.0.1": "internal",
                  "169.254.1.1": "internal", "203.0.113.5": "documentation", "8.8.8.8": "public"}
    v6 = {i.value: i.scope for i in ioc.extract("2001:db8::1 ::1 fe80::1 2606:4700:4700::1111")}
    assert v6["2001:db8::1"] == "documentation" and v6["::1"] == "internal"
    assert v6["fe80::1"] == "internal" and v6["2606:4700:4700::1111"] == "public"


def test_only_public_indicators_are_routable():
    items = {i.value: i for i in ioc.extract("10.0.0.1 203.0.113.9 8.8.8.8 CVE-2021-44228")}
    assert not items["10.0.0.1"].routable and not items["203.0.113.9"].routable
    assert items["8.8.8.8"].routable and not items["CVE-2021-44228"].routable


@pytest.mark.parametrize("text", [
    "config.py deploy.sh README.md parser.pl lib.rs build.cc archive.zip movie.mov",
    "version 1.2.3.4.5 and v10.0.0.1 and build 10.20.30.40.50",
    "mac 00:1a:2b:3c:4d:5e time 14:05:33 uuid 123e4567-e89b-12d3-a456-426614174000",
    "std::vector Foo::bar os.path requests.get data.json Node.js",
    "999.999.999.999 256.1.1.1",
    "number 12345678901234567890123456789012 word deadbeefdeadbeefdeadbeefdeadbeef",
    r"C:\Windows\System32\drivers\etc\hosts",
])
def test_false_positive_traps(text):
    assert ioc.extract(text) == []


def test_excluded_tld_is_still_accepted_in_a_url_or_email_context():
    """'.pl' is also the Perl extension, so a bare allegro.pl is skipped (documented trade-off),
    but when it is clearly a host it is kept."""
    assert "allegro-login.pl" not in _kinds("hosted on allegro-login.pl today").get("domain", [])
    assert "allegro-login.pl" in _kinds("see http://allegro-login.pl/x").get("domain", [])
    assert "allegro-login.pl" in _kinds("mail me@allegro-login.pl").get("domain", [])


def test_hash_rules_and_normalisation():
    h = "D41D8CD98F00B204E9800998ECF8427E"
    assert _kinds(f"MD5: {h}")["md5"] == [h.lower()]
    sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    kinds = _kinds(sha256)
    assert kinds == {"sha256": [sha256]}          # a SHA-256 is not also reported as an MD5/SHA-1 fragment


def test_dedupe_counts_and_context():
    items = ioc.extract("beacon 203.0.113.9 then 203.0.113.9 and again 203.0.113.9")
    assert len(items) == 1 and items[0].count == 3
    assert "beacon" in items[0].context


def test_url_host_ip_and_domain_are_both_captured():
    kinds = _kinds("fetched http://198.51.100.23:8080/p.bin and https://cdn.example.net/x).")
    assert "http://198.51.100.23:8080/p.bin" in kinds["url"]
    assert "https://cdn.example.net/x" in kinds["url"]          # trailing ")." stripped
    assert "198.51.100.23" in kinds["ipv4"] and "cdn.example.net" in kinds["domain"]


def test_cve_normalised_and_validated():
    assert _kinds("see cve-2021-44228 and CVE-21-1234")["cve"] == ["CVE-2021-44228"]


def test_per_type_cap(monkeypatch):
    monkeypatch.setattr(ioc, "MAX_PER_TYPE", 5)
    text = " ".join(f"203.0.113.{n}" for n in range(1, 40))
    assert len(ioc.extract(text)) == 5


def test_empty_and_none_input():
    assert ioc.extract("") == [] and ioc.extract(None) == []


# ---------- the labelled dataset is the quality bar ----------

def _eval_module():
    spec = importlib.util.spec_from_file_location("eval_intel", os.path.join(ROOT, "scripts", "eval_intel.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dataset_quality_bar():
    ev = _eval_module()
    cases = ev.load_cases(ev.DEFAULT_DATASET)
    totals, failures, _ = ev.evaluate(cases)
    tp = sum(v[0] for v in totals.values()); fp = sum(v[1] for v in totals.values()); fn = sum(v[2] for v in totals.values())
    p, r, f1 = ev.prf(tp, fp, fn)
    assert len(cases) >= 35
    assert p >= 0.99, f"precision {p:.3f}: {failures}"      # false positives are what hurt analysts most
    assert f1 >= 0.97, f"F1 {f1:.3f}: {failures}"
    # the only accepted miss is the documented '.pl' trade-off
    assert {x["case"] for x in failures} <= {"polish-tld"}


def test_trap_only_cases_have_zero_false_positives():
    ev = _eval_module()
    traps = [c for c in ev.load_cases(ev.DEFAULT_DATASET) if not any(c["expected"].values())]
    assert len(traps) >= 8
    for c in traps:
        assert ioc.extract(c["text"]) == [], c["id"]
