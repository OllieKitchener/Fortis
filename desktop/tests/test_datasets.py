"""The datasets themselves: schema, label correctness, leakage, provenance, frozen results, and regression gates."""
import asyncio
import importlib.util
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = os.path.join(ROOT, "training", "intel")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def vd():
    return _load_script("validate_datasets")


# ---------- the shipped datasets are valid ----------

def test_shipped_datasets_pass_every_check(vd):
    ioc, tri, errs = vd.validate_all()
    assert errs == []
    assert sum(len(v) for v in ioc.values()) >= 100 and sum(len(v) for v in tri.values()) >= 70


def test_origin_marks_merged_holdout_rows(vd):
    ioc, tri, _ = vd.validate_all()
    allowed = {"dev", "holdout_v1_burned", "holdout_v2_burned"}
    for rows in list(ioc.values()) + list(tri.values()):
        for r in rows:
            assert r.get("origin", "dev") in allowed
    assert any(r.get("origin") == "holdout_v2_burned" for r in ioc["ioc_dev.jsonl"])


def test_dev_triage_covers_every_severity_and_both_escalation_classes(vd):
    _, tri, _ = vd.validate_all()
    sev = {r["expected"]["severity"] for r in tri["triage_dev.jsonl"]}
    assert sev == set(vd.SEVERITIES)
    assert {r["expected"]["escalate"] for r in tri["triage_dev.jsonl"]} == {True, False}


def test_the_untouched_triage_holdout_is_not_in_the_dev_set(vd):
    _, tri, _ = vd.validate_all()
    dev_text = {r["text"] for r in tri["triage_dev.jsonl"]}
    assert not any(r["text"] in dev_text for r in tri["triage_holdout.jsonl"])


# ---------- the validator catches the mistakes it exists to catch ----------

def _ioc(**kw):
    row = {"id": "x", "category": "c", "difficulty": "easy", "text": "beacon to 203.0.113.9", "expected": {"ipv4": ["203.0.113.9"]}}
    row.update(kw)
    return row


def _tri(**exp):
    e = {"severity": "High", "escalate": True, "techniques": ["T1486"]}
    e.update(exp)
    return {"id": "t", "category": "c", "difficulty": "easy", "text": "files were encrypted", "expected": e}


def test_validator_accepts_a_good_row(vd):
    assert vd.validate_ioc_rows([_ioc()]) == [] and vd.validate_triage_rows([_tri()]) == []


@pytest.mark.parametrize("row,fragment", [
    (_ioc(expected={"ipv4": ["203.0.113.99"]}), "does not occur in the text"),            # label typo
    (_ioc(expected={"ipv4": ["3.0.113.9"]}), "does not occur"),                           # substring of a longer IP
    (_ioc(expected={"banana": ["x"]}), "unknown indicator type"),
    (_ioc(expected={"ipv4": ["203.0.113.9", "203.0.113.9"]}), "without duplicates"),
    (_ioc(difficulty="impossible"), "difficulty"),
    (_ioc(text="evil[.]com", expected={"domain": ["evil.com"]}), None),                    # defanged text is fine
    (_ioc(text="CVE\u20112021\u201144228", expected={"cve": ["CVE-2021-44228"]}), None),   # unicode hyphen is fine
    (_ioc(text="Peer 2001:0db8:0:0:0:ff00:42:8329", expected={"ipv6": ["2001:db8::ff00:42:8329"]}), None),
])
def test_validator_ioc_rules(vd, row, fragment):
    errs = vd.validate_ioc_rows([row])
    if fragment is None:
        assert errs == []
    else:
        assert any(fragment in e for e in errs), errs


def test_validator_flags_missing_fields(vd):
    bad = {"id": "x", "text": "t", "expected": {}}
    errs = vd.validate_ioc_rows([bad])
    assert any("missing field 'category'" in e for e in errs) and any("missing field 'difficulty'" in e for e in errs)


@pytest.mark.parametrize("exp,fragment", [
    ({"severity": "Catastrophic"}, "not in"),
    ({"severity": "High", "escalate": False}, "contradicts severity"),
    ({"severity": "Low", "escalate": True}, "contradicts severity"),
    ({"techniques": ["T9999"]}, "allow-list"),
    ({"notify_grc": "yes"}, "notify_grc"),
])
def test_validator_triage_rules(vd, exp, fragment):
    errs = vd.validate_triage_rows([_tri(**exp)])
    assert any(fragment in e for e in errs), errs


def test_validator_detects_duplicate_ids_and_leakage(vd):
    a = {"dev.jsonl": [_ioc(id="same")], "hold.jsonl": [_ioc(id="same", text="beacon to 203.0.113.9 now")]}
    errs = vd.check_unique_and_leakage(a)
    assert any("duplicate id 'same'" in e for e in errs) and any("near-duplicate" in e for e in errs)
    distinct = {"dev.jsonl": [_ioc(id="a")], "hold.jsonl": [_ioc(id="b", text="a completely different sentence about lateral movement")]}
    assert vd.check_unique_and_leakage(distinct) == []


# ---------- frozen first-run evidence ----------

@pytest.mark.parametrize("name", ["triage_holdout_v1_first_run", "triage_holdout_v2_first_run",
                                  "ioc_holdout_v1_first_run", "ioc_holdout_v2_first_run"])
def test_frozen_first_run_results_exist_and_are_marked(name):
    data = json.load(open(os.path.join(DIR, "results", name + ".json")))
    assert "FROZEN" in data["_note"] or "first run" in data["_note"].lower()
    assert data["_recorded"]


def test_the_recorded_generalisation_gap_is_real():
    """The point of the held-out sets: first-run scores are lower than dev. If this ever stops being true
    the sets have probably leaked into the tuning loop."""
    r = os.path.join(DIR, "results")
    dev = json.load(open(os.path.join(r, "triage_dev_final.json")))["dev"]["deterministic"]
    v2 = json.load(open(os.path.join(r, "triage_holdout_v2_first_run.json")))["holdout"]["deterministic"]
    assert v2["severity_accuracy"] < dev["severity_accuracy"] - 0.2
    assert v2["escalation"]["recall"] < dev["escalation"]["recall"] - 0.2
    ioc_dev = json.load(open(os.path.join(r, "ioc_dev_final.json")))
    ioc_v1 = json.load(open(os.path.join(r, "ioc_holdout_v1_first_run.json")))
    assert ioc_v1["micro"]["f1"] < ioc_dev["micro"]["f1"] - 0.03


# ---------- regression gates on dev (deliberately not on held-out) ----------

def test_triage_dev_regression_gate():
    ev = _load_script("eval_triage")
    rows = asyncio.run(ev.run(ev.load("dev"), use_llm=False))
    s = ev.score(rows)
    assert s["cases"] >= 50
    assert s["within_one"] >= 0.95 and s["severity_accuracy"] >= 0.85
    assert s["escalation"]["precision"] >= 0.95 and s["escalation"]["recall"] >= 0.9
    assert s["techniques"]["recall"] >= 0.95
    assert s["silent_missed_escalations"] <= 2


def test_triage_eval_reports_silent_misses_on_the_holdout():
    """Not a quality gate: documents that the safety-net metric exists and is computed on held-out data."""
    ev = _load_script("eval_triage")
    s = ev.score(asyncio.run(ev.run(ev.load("holdout"), use_llm=False)))
    assert {"unclassified", "missed_but_flagged_for_review", "silent_missed_escalations", "silent_miss_rate"} <= set(s)
    assert s["missed_but_flagged_for_review"] >= 1                 # the safety net does catch some zero-evidence alerts
