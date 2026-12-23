#!/usr/bin/env python3
"""Evaluate Fortis threat-intel extraction against a labelled dataset.

    python scripts/eval_intel.py                      # IOC extraction, human-readable
    python scripts/eval_intel.py --json out.json      # machine-readable results
    python scripts/eval_intel.py --min-f1 0.95        # exit 1 if micro-F1 is below the bar (for CI)
    python scripts/eval_intel.py --kev                # also check KEV lookup against the catalogue in use

Metrics are computed per indicator type and overall (micro-averaged):
precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = harmonic mean. A case that
contains only 'trap' text (filenames, versions, MACs ...) and expects nothing
measures false positives directly.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.intel import ioc as ioc_mod  # noqa: E402

DEFAULT_DATASET = os.path.join(ROOT, "training", "intel", "ioc_dev.jsonl")
HOLDOUT_DATASET = os.path.join(ROOT, "training", "intel", "ioc_holdout.jsonl")
# Well-known KEV entries (positives) and syntactically valid IDs that are not in KEV (negatives).
KEV_POSITIVES = ["CVE-2021-44228", "CVE-2017-0144", "CVE-2014-0160", "CVE-2021-26855", "CVE-2019-0708",
                 "CVE-2020-1472", "CVE-2021-34527", "CVE-2022-22965", "CVE-2023-4966", "CVE-2023-34362"]
KEV_NEGATIVES = ["CVE-2099-0001", "CVE-2098-12345"]


def load_cases(path):
    if not os.path.exists(path):
        sys.exit(f"{path} does not exist. There is no untouched IOC held-out set right now (the previous ones were used to fix "
                 "the extractor and merged into the dev set). Write a new one from REAL incident text, score it once, "
                 "and record the result in training/intel/results/ before changing the extractor.")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(cases):
    totals = {}      # type -> [tp, fp, fn]
    failures = []
    latencies = []
    for case in cases:
        t0 = time.perf_counter()
        got = {}
        for i in ioc_mod.extract(case["text"]):
            got.setdefault(i.type, set()).add(i.value)
        latencies.append((time.perf_counter() - t0) * 1000)
        exp = {k: set(v) for k, v in case["expected"].items()}
        for kind in set(got) | set(exp):
            g, e = got.get(kind, set()), exp.get(kind, set())
            row = totals.setdefault(kind, [0, 0, 0])
            row[0] += len(g & e)
            row[1] += len(g - e)
            row[2] += len(e - g)
            if g != e:
                failures.append({"case": case["id"], "type": kind, "missing": sorted(e - g), "unexpected": sorted(g - e)})
    return totals, failures, latencies


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate_kev():
    from core.intel import kev
    cat = kev.load()
    pos = sum(1 for c in KEV_POSITIVES if c in cat.entries)
    neg_wrong = sum(1 for c in KEV_NEGATIVES if c in cat.entries)
    return {"catalogue": cat.describe(), "complete": cat.complete,
            "positives_found": pos, "positives_total": len(KEV_POSITIVES),
            "negatives_wrongly_found": neg_wrong, "negatives_total": len(KEV_NEGATIVES)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None, help="path to a .jsonl file (default: the dev set)")
    ap.add_argument("--split", choices=["dev", "holdout"], default="dev", help="dev = tune against it; holdout = score only for reporting")
    ap.add_argument("--json", help="write full results to this file")
    ap.add_argument("--min-f1", type=float, default=None, help="exit 1 if micro-F1 is below this")
    ap.add_argument("--kev", action="store_true", help="also evaluate KEV lookup")
    args = ap.parse_args()

    cases = load_cases(args.dataset or (HOLDOUT_DATASET if args.split == "holdout" else DEFAULT_DATASET))
    totals, failures, lat = evaluate(cases)
    tp = sum(v[0] for v in totals.values()); fp = sum(v[1] for v in totals.values()); fn = sum(v[2] for v in totals.values())
    p, r, f = prf(tp, fp, fn)

    print(f"IOC extraction ({args.split if not args.dataset else args.dataset}) on {len(cases)} cases ({sum(1 for c in cases if not any(c['expected'].values()))} trap-only)")
    print(f"{'type':8} {'TP':>4} {'FP':>4} {'FN':>4} {'prec':>6} {'rec':>6} {'F1':>6}")
    for kind in ioc_mod.TYPE_ORDER:
        if kind in totals:
            a, b, c = totals[kind]
            pp, rr, ff = prf(a, b, c)
            print(f"{kind:8} {a:4} {b:4} {c:4} {pp:6.3f} {rr:6.3f} {ff:6.3f}")
    print(f"{'micro':8} {tp:4} {fp:4} {fn:4} {p:6.3f} {r:6.3f} {f:6.3f}")
    print(f"latency: mean {sum(lat)/len(lat):.3f} ms, max {max(lat):.3f} ms per case")
    if failures:
        print("\nDisagreements:")
        for x in failures:
            print(f"  {x['case']} [{x['type']}] missing={x['missing']} unexpected={x['unexpected']}")

    out = {"cases": len(cases), "micro": {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn},
           "per_type": {k: dict(zip(("tp", "fp", "fn"), v)) for k, v in totals.items()},
           "failures": failures, "latency_ms_mean": sum(lat) / len(lat)}
    if args.kev:
        out["kev"] = evaluate_kev()
        print("\nKEV lookup:", json.dumps(out["kev"], indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    if args.min_f1 is not None and f < args.min_f1:
        print(f"\nFAIL: micro-F1 {f:.3f} < {args.min_f1}")
        sys.exit(1)


if __name__ == "__main__":
    main()
