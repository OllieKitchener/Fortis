# SOC alert-triage agent

`/triage <alert text>` in chat (or `POST /agent/triage`, `POST /agent/queue`) turns a raw alert into a triage note a
Tier 1 analyst can act on: severity, escalation target, ATT&CK techniques with the evidence that triggered them,
indicators and KEV status, NIST SP 800-61 response actions, and the reasoning behind the verdict.

## Architecture: tools first, model second, guardrails last

```
alert text
  -> extract_iocs      core/intel/ioc.py       indicators, scope (public/internal)
  -> check_kev         core/intel/kev.py       CISA Known Exploited Vulnerabilities
  -> map_attack        core/agent/attack.py    ~60 techniques, each hit keeps its evidence text
  -> score             core/agent/triage.py    transparent points + evidence FLOORS  => baseline verdict
  -> retrieve_playbooks   (optional) the client's own uploaded playbooks/policies
  -> llm_refine        (optional) the local model writes the narrative and may propose more
  -> guardrails        always applied after the model
```

The verdict never depends on the model being present: with the model off, missing, slow or returning junk, the
deterministic verdict is returned and the trace says why.

## Guardrails (what the model cannot do)

| Risk | Guardrail |
|---|---|
| Model lowers a serious alert | Evidence floors (impact, credential dumping, KEV ransomware, C2, exfiltration, DC dumps...) are a hard minimum; lowering is also limited to one level |
| Model invents ATT&CK IDs | Every ID is checked against an allow-list; unknown IDs are dropped and counted; model-only techniques are labelled `llm` with no evidence |
| Model inflates priority | Allowed (cost: analyst time) but only to High without deterministic evidence, always labelled "raised by the model - verify" and confidence is capped at medium |
| Advice destroys evidence | Actions that delete logs/evidence, disable logging, `rm -rf`, wipe, `drop database` are dropped |
| Prompt injection in the alert | Alert is fenced as untrusted data; instruction-like text is detected and flagged, the model's severity is ignored, and "benign"/"blocked" claims in the text are ignored for scoring |
| Forged "approved / pen test" wording | Benign context can reduce severity but never dismiss it: severe activity is capped at Medium and the plan adds "verify the authorisation" |
| Live malicious links in output | URLs in model text are defanged |
| "No rule matched" read as "safe" | Such alerts are marked **unclassified** (not "benign"), confidence low, and require manual review |

## Settings

`FORTIS_AGENT_ENABLED=1`, `FORTIS_AGENT_LLM=1` (0 = deterministic only), `FORTIS_AGENT_LLM_TIMEOUT=120`.

## Who it serves

Tier 1: fast, explainable triage and a ranked queue (`/triage` on several alerts or an uploaded log). Tier 2 / IR
lead: escalation target, containment/eradication/recovery steps by NIST phase, the trace for the case record.
GRC / DPO: a flag when personal data or exfiltration may have a reporting duty. Threat intel: indicators and KEV
status ready for export (`/intel/...`).

## Evaluation

`python scripts/eval_triage.py [--split dev|holdout|both] [--llm] [--json out.json]`; datasets and the frozen
first-run results are documented in `training/intel/README.md`. Be aware that on the held-out set the
deterministic engine alone missed most escalations; the model step and the unclassified safety net exist to
cover that gap, and the model step still has to be measured on your machine with `--llm`.

## Limits

Rules cover common endpoint, identity, web, email, network and ransomware patterns, not DoS, BEC or cloud-misconfiguration
alerts. ATT&CK mapping is evidence-based but not exhaustive. Severity is decision support: a person decides.
