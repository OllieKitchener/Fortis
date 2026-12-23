#!/usr/bin/env python3
"""Evaluate the SOC triage agent against analyst-labelled alerts.

    python scripts/eval_triage.py                     # deterministic engine, dev set
    python scripts/eval_triage.py --split holdout     # held-out set (do NOT tune against it)
    python scripts/eval_triage.py --split both --json results.json
    python scripts/eval_triage.py --llm               # also run the real local model + guardrails
    python scripts/eval_triage.py --min-escalation-recall 0.9   # CI gate

Metrics
  severity accuracy        exact match with the analyst label
  within-one accuracy      predicted severity is at most one level away
  under-triage rate        predicted LOWER than the label (the dangerous direction)
  over-triage rate         predicted HIGHER than the label (alert fatigue)
  escalation P / R / F1    escalate=True is the positive class; recall = missed escalations matter most
  ATT&CK technique P/R/F1  micro-averaged over exact technique IDs
  GRC notification acc.    notify_grc agreement
With --llm: how many model proposals the guardrails had to correct (severity, unknown
technique IDs, destructive advice) and how often the model step produced a usable result.
"""
import argparse
import asyncio
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.agent import triage as T  # noqa: E402

DIR = os.path.join(ROOT, "training", "intel")
SPLITS = {"dev": "triage_dev.jsonl", "holdout": "triage_holdout.jsonl"}


def load(split):
    with open(os.path.join(DIR, SPLITS[split]), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


async def run(cases, use_llm):
    rows = []
    for c in cases:
        t0 = time.perf_counter()
        r = await T.triage(c["text"], None, use_llm=use_llm)
        rows.append((c, r, (time.perf_counter() - t0) * 1000))
    return rows


def score(rows):
    n = len(rows)
    exact = within = under = over = 0
    esc = [0, 0, 0]          # tp fp fn
    tech = [0, 0, 0]
    grc_ok = 0
    unclassified = silent = flagged = 0
    by_cat = {}
    misses = []
    for c, r, _ in rows:
        e = c["expected"]
        pi, ei = T.SEVERITIES.index(r.severity), T.SEVERITIES.index(e["severity"])
        exact += pi == ei
        within += abs(pi - ei) <= 1
        under += pi < ei
        over += pi > ei
        unclassified += r.unclassified
        if r.escalate and e["escalate"]: esc[0] += 1
        elif r.escalate and not e["escalate"]: esc[1] += 1
        elif not r.escalate and e["escalate"]:
            esc[2] += 1
            if r.unclassified: flagged += 1      # missed by the rules but flagged for human review
            else: silent += 1                    # missed AND presented as classified: the dangerous case
        got = {t["id"] for t in r.techniques}
        exp = set(e["techniques"])
        tech[0] += len(got & exp); tech[1] += len(got - exp); tech[2] += len(exp - got)
        grc_ok += r.notify_grc == e.get("notify_grc", False)
        cat = by_cat.setdefault(c["category"], [0, 0])
        cat[0] += pi == ei
        cat[1] += 1
        if pi != ei or r.escalate != e["escalate"] or got != exp:
            misses.append({"id": c["id"], "expected": e["severity"], "got": r.severity, "score": r.score,
                           "escalate_expected": e["escalate"], "escalate_got": r.escalate,
                           "missing_techniques": sorted(exp - got), "extra_techniques": sorted(got - exp)})
    ep, er, ef = prf(*esc)
    tp_, tr_, tf_ = prf(*tech)
    return {
        "cases": n,
        "severity_accuracy": exact / n, "within_one": within / n,
        "under_triage_rate": under / n, "over_triage_rate": over / n,
        "escalation": {"precision": ep, "recall": er, "f1": ef, "tp": esc[0], "fp": esc[1], "fn": esc[2]},
        "techniques": {"precision": tp_, "recall": tr_, "f1": tf_, "tp": tech[0], "fp": tech[1], "fn": tech[2]},
        "grc_accuracy": grc_ok / n,
        "unclassified": unclassified, "missed_but_flagged_for_review": flagged, "silent_missed_escalations": silent,
        "silent_miss_rate": silent / max(1, esc[0] + esc[2]),
        "by_category": {k: {"correct": v[0], "total": v[1]} for k, v in by_cat.items()},
        "latency_ms_mean": sum(ms for *_, ms in rows) / n,
        "misses": misses,
    }


def llm_stats(rows):
    used = sum(1 for _, r, _ in rows if r.llm_used)
    notes = [g for _, r, _ in rows for g in r.guardrails]
    return {"model_step_usable": used, "of": len(rows),
            "severity_corrections": sum("Model proposed" in g or "limited to one level" in g or "invalid severity" in g for g in notes),
            "unknown_technique_ids_removed": sum("unknown ATT&CK" in g for g in notes),
            "destructive_actions_dropped": sum("destroy evidence" in g for g in notes),
            "injection_flags": sum(1 for _, r, _ in rows if r.injection_suspected)}


def show(name, s):
    print(f"\n=== {name}: {s['cases']} alerts ===")
    print(f"severity accuracy      {s['severity_accuracy']:.3f}   within-one {s['within_one']:.3f}")
    print(f"under-triage {s['under_triage_rate']:.3f}   over-triage {s['over_triage_rate']:.3f}")
    e, t = s["escalation"], s["techniques"]
    print(f"escalation  P {e['precision']:.3f}  R {e['recall']:.3f}  F1 {e['f1']:.3f}   (missed escalations: {e['fn']}, false escalations: {e['fp']})")
    print(f"ATT&CK      P {t['precision']:.3f}  R {t['recall']:.3f}  F1 {t['f1']:.3f}   (TP {t['tp']} FP {t['fp']} FN {t['fn']})")
    print(f"GRC notification accuracy {s['grc_accuracy']:.3f}   mean latency {s['latency_ms_mean']:.1f} ms")
    print(f"unclassified alerts {s['unclassified']}   missed escalations flagged for human review {s['missed_but_flagged_for_review']}"
          f"   SILENT missed escalations {s['silent_missed_escalations']} (silent-miss rate {s['silent_miss_rate']:.3f})")
    if s["misses"]:
        print("disagreements:")
        for m in s["misses"]:
            extra = []
            if m["missing_techniques"]: extra.append("missing " + ",".join(m["missing_techniques"]))
            if m["extra_techniques"]: extra.append("extra " + ",".join(m["extra_techniques"]))
            print(f"  {m['id']:26} expected {m['expected']:13} got {m['got']:13} (score {m['score']:>2}) {'; '.join(extra)}")


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "holdout", "both"], default="dev")
    ap.add_argument("--llm", action="store_true", help="also run the loaded local model with guardrails")
    ap.add_argument("--json")
    ap.add_argument("--min-escalation-recall", type=float)
    args = ap.parse_args()

    out = {}
    worst_recall = 1.0
    for split in (["dev", "holdout"] if args.split == "both" else [args.split]):
        cases = load(split)
        rows = await run(cases, use_llm=False)
        s = score(rows)
        show(f"{split} (deterministic engine)", s)
        out[split] = {"deterministic": s}
        worst_recall = min(worst_recall, s["escalation"]["recall"])
        if args.llm:
            lrows = await run(cases, use_llm=True)
            ls = score(lrows)
            show(f"{split} (with model + guardrails)", ls)
            out[split]["with_model"] = ls
            out[split]["guardrail_activity"] = llm_stats(lrows)
            print("guardrail activity:", json.dumps(out[split]["guardrail_activity"]))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    if args.min_escalation_recall is not None and worst_recall < args.min_escalation_recall:
        print(f"\nFAIL: escalation recall {worst_recall:.3f} < {args.min_escalation_recall}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
