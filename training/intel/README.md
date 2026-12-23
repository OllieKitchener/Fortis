# Fortis threat-intel datasets (datasheet)

Original, labelled datasets written for this project to measure the **IOC extractor** and the **SOC
alert-triage agent**. They are small by design: each case is a realistic SOC artefact whose label could be
checked by a person.

| File | Task | Cases | Role |
|---|---|---|---|
| `ioc_dev.jsonl` | extract indicators of compromise | 104 (26 trap-only) | development / regression |
| `triage_dev.jsonl` | triage a SOC alert | 50 | development / regression |
| `triage_holdout.jsonl` | triage a SOC alert | 20 | **held-out v2: untouched since its first scoring** |
| `results/*.json` | frozen first-run scores and final dev scores | | evidence |

There is currently **no untouched IOC held-out set** (see "Split lifecycle"). Write one from real incident text
before quoting generalisation numbers.

## Provenance and honesty statement

* **Synthetic.** Every case was written for this project to imitate formats analysts see (Sysmon, EDR JSON, CEF,
  Zeek, proxy CSV, email headers, SSH/Apache logs, SIEM alert text, ticket notes). **No real customer or incident
  data is included.**
* **Safe values.** IPv4 addresses come from the RFC 5737 documentation ranges (192.0.2.0/24, 198.51.100.0/24,
  203.0.113.0/24) or RFC 1918 space, IPv6 from 2001:db8::/32, and domains use `example.*` or invented names. Some
  invented names (for example `evil-cdn.xyz`) could coincide with a real registration; they are never meant to
  identify a real host. Hashes are public examples (empty-file hashes, `"test"`) or random-looking values.
* **Authorship.** Drafted with AI assistance and reviewed/labelled by judgement of a security analyst's reasoning,
  then validated mechanically (`scripts/validate_datasets.py`). The author of the submission must disclose AI
  assistance according to their institution's rules and should add and relabel cases themselves.
* **Not independent.** The dev sets were written while the tools were being built, so scores on them are
  *regression guards*, not estimates of real-world accuracy. Only a held-out set scored before tuning estimates
  generalisation, and every held-out set here has been written by the same author as the tool.

## Schema

IOC row: `{"id","category","difficulty","text","expected":{type:[values]},"origin"?}`. Types: `url domain ipv4 ipv6
email md5 sha1 sha256 cve`. Values are normalised (refanged, lower-case hashes/domains/hosts, canonical IPv6).
Internal and documentation IPs **are** extracted (scope classification is a separate step). A row whose `expected`
is empty is a **trap**: text full of things that look like indicators but are not (file names, versions, MAC
addresses, GUIDs, OIDs, git hashes, Java packages, base64).

Triage row: `{"id","category","difficulty","text","expected":{"severity","escalate","techniques":[ATT&CK ids],"notify_grc"},"origin"?}`.
Severity is one of Informational, Low, Medium, High, Critical. **Policy: escalate is true exactly when severity is
High or Critical** (enforced by the validator). `notify_grc` marks cases with a possible reportable data breach.
Technique IDs must exist in `core/agent/attack.py` (the allow-list the agent also uses to reject invented IDs).

## Labelling policy

* A label is what a competent Tier 2 analyst would conclude from the text alone, *before* running the tool.
* Blocked or quarantined activity is still worth a ticket (Low) unless the text says it was authorised/benign.
* Authorised or approved activity (pen test, scheduled scan, approved change) is labelled Informational/Low,
  but the **tool deliberately caps severe-looking "benign" alerts at Medium** and asks for verification, because
  benign wording can be forged inside logged fields. Such cases therefore show a disagreement by design.
* ATT&CK labels list techniques the text gives evidence for, not techniques that merely commonly co-occur.
* Judgement calls are expected. Two triage dev cases (`kerberoasting`, `cobalt-strike`) are left in as honest
  analyst disagreements with the engine, not tuned away.

## Split lifecycle (how overfitting is controlled)

1. Write a held-out set. 2. **Score it once, before changing any rule**, and save the result
(`results/*_first_run.json`, marked FROZEN). 3. Fix the general defects it exposed. 4. That set is now *burned*:
merge it into dev (rows keep `origin: holdout_v*_burned`) and write a fresh one. A set that has driven a fix can no
longer estimate generalisation.

Four held-out sets have been used this way; the evidence is in `results/`:

| Held-out set (first run, rules untouched) | cases | severity acc. | within one | escalation P / R | other |
|---|---|---|---|---|---|
| triage v1 | 20 | 0.55 | 0.75 | 0.80 / 0.67 | ATT&CK F1 0.81 |
| **triage v2 (current, unburned)** | 20 | **0.30** | **0.60** | **0.75 / 0.27** | ATT&CK F1 0.84; 6 of 11 escalations missed *silently*, 2 flagged for review |
| IOC v1 | 37 | | | | precision 0.92, recall 0.93, F1 0.93 |
| IOC v2 | 27 | | | | precision 1.00, recall 0.91, F1 0.95 |

For comparison, the deterministic triage engine scores **severity 0.92, within-one 0.98, escalation P 1.00 / R 0.96,
ATT&CK F1 0.99** on triage dev (50), and the extractor **precision 1.00, recall 0.994, F1 0.997** on IOC dev (104).
The gap between dev and held-out is the main finding: rules tuned on known phrasing do not generalise to unseen
phrasing, which is why the agent adds a model step, a safety net (`unclassified` alerts are flagged for human
review) and the silent-miss metric. The first run on the original 30 triage dev cases, recorded from the console
before any tuning, was severity accuracy 0.43, within-one 0.83, escalation recall 0.50, ATT&CK F1 0.92.

Triage v2 was re-scored after the asymmetric model guardrail and the unit-test-driven fixes: its deterministic
severity and escalation numbers were identical to the first run.

## Metrics

IOC: per-type and micro precision/recall/F1 (`scripts/eval_intel.py`). Triage: severity accuracy, within-one,
under-/over-triage, escalation precision/recall, ATT&CK precision/recall/F1, GRC-notification accuracy,
**silent missed escalations** (an escalation-worthy alert that the tool neither escalated nor flagged
`unclassified`), and with `--llm` the number of model proposals the guardrails had to correct
(`scripts/eval_triage.py`).

## Known gaps

* Bare domains on `.pl .sh .py .rs .md .cc .so .zip .mov` (also file extensions) are skipped unless they occur in a
  URL or e-mail address (`polish-tld` case). Homoglyph/IDN domains are not normalised.
* Triage dev is skewed towards High (19 of 50) and has few Medium/Low cases, so accuracy is flattered by class
  imbalance; use the per-category and within-one figures too.
* Categories are uneven (endpoint and web dominate; cloud, SaaS/identity and DoS are thin), and denial-of-service,
  business-email-compromise and cloud-exposure alerts are outside the rule engine's coverage (they are the
  silent misses on triage v2).
* All metrics except the `--llm` rows are for the deterministic engine. The model step has **not** been scored
  here (no real model was available); run `python scripts/eval_triage.py --split both --llm` on your machine.

## Adding cases

Append rows, then run `python scripts/validate_datasets.py`. For a new held-out set use **real, de-identified**
alerts or public incident write-ups with your own labels, keep it out of the tuning loop, run
`python scripts/eval_triage.py --split holdout --json training/intel/results/<name>_first_run.json` once, and
only then fix what it shows.
