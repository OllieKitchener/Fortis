# Threat-intelligence enrichment

Deterministic (non-LLM) IOC extraction and CVE enrichment, added so that Fortis answers about
vulnerabilities from **authoritative data instead of model memory**, and so that analysts get
indicators in a form they can paste into tickets or import into other tools.

## What it does

| Capability | Where | Notes |
|---|---|---|
| IOC extraction (URL, domain, IPv4/IPv6, e-mail, MD5/SHA-1/SHA-256, CVE) | `core/intel/ioc.py` | Understands defanged input (`hxxp`, `[.]`, `[@]`, `evil dot com`), classifies IPs as `public` / `internal` / `documentation`, avoids file names, version numbers, MAC addresses and timestamps |
| CISA KEV lookup | `core/intel/kev.py` | live download -> local cache (24 h) -> stale cache -> small bundled seed. **With only the seed, a CVE is reported as "unknown", never as "not listed"** |
| NVD lookup (CVSS, description) | `core/intel/nvd.py` | **Off by default** (`FORTIS_NVD_LOOKUP=1`): it sends the CVE ID to nvd.nist.gov |
| Grounding of model answers | `core/rag.py` | CVEs/IOCs in the question are looked up and injected first in the prompt, with an instruction not to invent exploitation status or CVSS values |
| Chat commands | `core/routers/chat.py` | "extract the IOCs", "is CVE-... in KEV?", "check these CVEs" are answered deterministically with no model call |
| Report section | `core/reports/` | DOCX/PDF/PPTX reports get a *Threat Intelligence Enrichment* section built by code, not by the model |
| Exports | `/intel/engagement/{id}/csv`, `/stix` | CSV and STIX 2.1 bundle of **public** indicators only (marked `unknown`: extraction is not a verdict) |

## API

```
POST /intel/extract                   {"text": "..."}      -> IOCs + CVE status
GET  /intel/engagement/{id}                                -> same, for uploaded documents
GET  /intel/engagement/{id}/csv                            -> blocklist-style CSV
GET  /intel/engagement/{id}/stix                           -> STIX 2.1 bundle
GET  /intel/status      POST /intel/refresh                -> catalogue state / force download
```

## Settings

`FORTIS_INTEL_ENABLED=1`, `FORTIS_INTEL_ONLINE=1` (set 0 for fully offline use), `FORTIS_KEV_TTL_HOURS=24`,
`FORTIS_KEV_URL`, `FORTIS_NVD_LOOKUP=0`, `NVD_API_KEY`.

## Evaluating it

```
python scripts/eval_intel.py                  # precision / recall / F1 per indicator type
python scripts/eval_intel.py --min-f1 0.97    # non-zero exit if quality regresses (CI)
python scripts/eval_intel.py --kev            # also check the KEV lookup
python scripts/check_intel_feeds.py [--nvd]   # one-off check that the LIVE feeds parse (needs internet)
```

The labelled datasets, their provenance, label policy, split lifecycle and the full result history are documented in
`training/intel/README.md`. In short: `ioc_dev.jsonl` has 104 cases (26 are false-positive traps made of file names,
versions, MAC addresses, GUIDs, git hashes, Java packages...), every case was written for this project, and the
extractor is deliberately precision-focused: a false positive wastes an analyst's time, so bare domains are only
accepted for a curated TLD list. Held-out sets were scored once before each round of fixes; on the first IOC held-out
set precision was 0.92 / recall 0.93 (dev 1.00 / 0.99), which is the realistic expectation for unseen text.
Validate the datasets with `python scripts/validate_datasets.py`.

## Limitations (be honest about these in the report)

- The dataset is small and was authored alongside the extractor, so the scores are a regression
  guard, not an independent benchmark. Extend it with real incident text before quoting numbers.
- Extraction is not attribution or a malicious verdict; STIX indicators are labelled `unknown`.
- The bundled seed contains only 13 well-known KEV entries. Refresh when online for a complete answer.
- The live KEV/NVD parsers follow the published JSON schemas but are verified with recorded fixtures;
  run `scripts/check_intel_feeds.py` to confirm them against the live services.
- Hashes are not looked up against any malware reputation service (that would send data off-machine).
