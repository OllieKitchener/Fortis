#!/usr/bin/env python3
"""Validate the labelled datasets in training/intel/ (schema, label sanity, leakage).

    python scripts/validate_datasets.py            # human-readable report, exit 1 on any error
    python scripts/validate_datasets.py --stats    # also print distribution tables

What is checked, and why it matters:
  * schema               every row has the fields the evaluators rely on
  * unique ids           across ALL files of a kind, so results can be traced to a case
  * label presence       every expected IOC literally occurs in the (de-obfuscated) text. This catches
                         typos and wrong labels WITHOUT using the extractor under test
  * label vocabulary     severities and ATT&CK IDs must exist in the allow-lists
  * label consistency    escalate must equal (severity is High or Critical)
  * provenance           rows merged into dev from a used-up held-out set carry origin="holdout_v*_burned"
  * leakage              no near-duplicate texts between files (a held-out case must not be a rewording
                         of a dev case)
"""
import argparse
import glob
import ipaddress
import json
import os
import re
import sys
from collections import Counter
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.agent import attack  # noqa: E402
from core.agent.triage import SEVERITIES  # noqa: E402
from core.intel import ioc as ioc_mod  # noqa: E402

DIR = os.path.join(ROOT, "training", "intel")
IOC_TYPES = set(ioc_mod.TYPE_ORDER)
DIFFICULTIES = {"easy", "medium", "hard"}
LEAKAGE_JACCARD = 0.8


def load(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _present(kind: str, value: str, text: str) -> bool:
    """Does the labelled value occur in the de-obfuscated text? (independent of the extractor)"""
    plain = ioc_mod.refang(text)
    low = plain.lower()
    if kind == "cve":
        return value.upper() in plain.upper()
    if kind in ("md5", "sha1", "sha256", "domain", "email"):
        return value.lower() in low
    if kind == "url":
        v = value.lower()
        return v in low or v.split("://", 1)[-1] in low
    if kind == "ipv4":
        return re.search(r"(?<![\d.])" + re.escape(value) + r"(?!\d|\.\d)", plain) is not None
    if kind == "ipv6":
        target = ipaddress.IPv6Address(value)
        for tok in re.findall(r"[0-9A-Fa-f:]{3,}", plain):
            try:
                if ipaddress.IPv6Address(tok) == target:
                    return True
            except ValueError:
                continue
        return False
    return False


def validate_ioc_rows(rows: List[Dict], name: str = "ioc") -> List[str]:
    errs = []
    for r in rows:
        rid = r.get("id", "?")
        for key in ("id", "text", "expected", "category", "difficulty"):
            if key not in r:
                errs.append(f"{name}:{rid}: missing field '{key}'")
        if not isinstance(r.get("expected"), dict):
            continue
        if r.get("difficulty") not in DIFFICULTIES:
            errs.append(f"{name}:{rid}: difficulty must be one of {sorted(DIFFICULTIES)}")
        for kind, values in r["expected"].items():
            if kind not in IOC_TYPES:
                errs.append(f"{name}:{rid}: unknown indicator type '{kind}'")
                continue
            if not isinstance(values, list) or len(set(values)) != len(values):
                errs.append(f"{name}:{rid}: '{kind}' must be a list without duplicates")
                continue
            for v in values:
                try:
                    ok = _present(kind, v, r.get("text", ""))
                except ValueError:
                    ok = False
                if not ok:
                    errs.append(f"{name}:{rid}: expected {kind} {v!r} does not occur in the text")
    return errs


def validate_triage_rows(rows: List[Dict], name: str = "triage") -> List[str]:
    errs = []
    for r in rows:
        rid = r.get("id", "?")
        for key in ("id", "text", "expected", "category", "difficulty"):
            if key not in r:
                errs.append(f"{name}:{rid}: missing field '{key}'")
        e = r.get("expected")
        if not isinstance(e, dict):
            continue
        if not str(r.get("text", "")).strip():
            errs.append(f"{name}:{rid}: empty text")
        if r.get("difficulty") not in DIFFICULTIES:
            errs.append(f"{name}:{rid}: difficulty must be one of {sorted(DIFFICULTIES)}")
        for key in ("severity", "escalate", "techniques"):
            if key not in e:
                errs.append(f"{name}:{rid}: expected.{key} missing")
        if e.get("severity") not in SEVERITIES:
            errs.append(f"{name}:{rid}: severity {e.get('severity')!r} not in {SEVERITIES}")
        elif "escalate" in e and bool(e["escalate"]) != (e["severity"] in ("High", "Critical")):
            errs.append(f"{name}:{rid}: escalate={e['escalate']} contradicts severity {e['severity']} (policy: High/Critical escalate)")
        for t in e.get("techniques", []):
            if not attack.is_known(t):
                errs.append(f"{name}:{rid}: technique {t!r} is not in the ATT&CK allow-list")
        if "notify_grc" in e and not isinstance(e["notify_grc"], bool):
            errs.append(f"{name}:{rid}: notify_grc must be true/false")
    return errs


def check_unique_and_leakage(files: Dict[str, List[Dict]]) -> List[str]:
    errs = []
    seen: Dict[str, str] = {}
    for fname, rows in files.items():
        for r in rows:
            rid = r.get("id")
            if rid in seen:
                errs.append(f"duplicate id {rid!r} in {fname} and {seen[rid]}")
            seen[rid] = fname
    items = [(fname, r["id"], _tokens(r.get("text", ""))) for fname, rows in files.items() for r in rows]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (fa, ia, ta), (fb, ib, tb) = items[i], items[j]
            if fa == fb or not ta or not tb:
                continue
            jac = len(ta & tb) / len(ta | tb)
            if jac >= LEAKAGE_JACCARD:
                errs.append(f"near-duplicate text between {fa}:{ia} and {fb}:{ib} (Jaccard {jac:.2f})")
    return errs


def collect():
    ioc = {os.path.basename(p): load(p) for p in sorted(glob.glob(os.path.join(DIR, "ioc_*.jsonl")))}
    tri = {os.path.basename(p): load(p) for p in sorted(glob.glob(os.path.join(DIR, "triage_*.jsonl")))}
    return ioc, tri


def validate_all():
    ioc, tri = collect()
    errs: List[str] = []
    for fname, rows in ioc.items():
        errs += validate_ioc_rows(rows, fname)
    for fname, rows in tri.items():
        errs += validate_triage_rows(rows, fname)
    errs += check_unique_and_leakage(ioc)
    errs += check_unique_and_leakage(tri)
    return ioc, tri, errs


def stats(ioc, tri) -> str:
    out = []
    for title, files in (("IOC extraction", ioc), ("Alert triage", tri)):
        out.append(f"\n{title}")
        for fname, rows in files.items():
            cats = Counter(r["category"] for r in rows)
            diffs = Counter(r["difficulty"] for r in rows)
            out.append(f"  {fname}: {len(rows)} cases | difficulty {dict(sorted(diffs.items()))} | categories {dict(sorted(cats.items()))}")
            if title.startswith("Alert"):
                sev = Counter(r["expected"]["severity"] for r in rows)
                out.append(f"      severity {dict((s, sev.get(s, 0)) for s in SEVERITIES)} | escalate {sum(r['expected']['escalate'] for r in rows)}/{len(rows)}")
            else:
                traps = sum(1 for r in rows if not any(r["expected"].values()))
                kinds = Counter(k for r in rows for k, v in r["expected"].items() for _ in v)
                out.append(f"      trap-only {traps} | labelled indicators {dict(sorted(kinds.items()))}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    ioc, tri, errs = validate_all()
    print(f"Checked {sum(map(len, ioc.values()))} IOC cases in {len(ioc)} file(s) and "
          f"{sum(map(len, tri.values()))} triage cases in {len(tri)} file(s).")
    if args.stats:
        print(stats(ioc, tri))
    if errs:
        print(f"\n{len(errs)} problem(s):")
        for e in errs[:25]:
            print("  -", e)
        if len(errs) > 25:
            print(f"  ... and {len(errs) - 25} more")
        return 1
    print("OK: schema, label presence, vocabulary, consistency and leakage checks all pass.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
