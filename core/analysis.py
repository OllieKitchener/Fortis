"""
Turns an engagement's uploaded documents into a structured SecurityReport.

Two paths, chosen automatically by total content size:

- Flat path (small engagements, <= settings.hierarchical_threshold_tokens of
  uploaded content): every chunk fits comfortably in one context window
  alongside framework references, so a single LLM call produces the full
  report directly. Fast, cheap, and simplest to reason about.

- Map-reduce path (large engagements): flat retrieval would either truncate
  content or blow the context window, silently dropping findings. Instead:
    MAP    -- each file's chunks are grouped into token-bounded batches;
              each batch is analyzed independently for candidate findings
              plus a short summary, grounded only in that batch's text.
    REDUCE -- all candidate findings + per-file summaries + framework
              reference context are combined in one final pass that dedupes
              overlapping findings, assigns framework mappings, and writes
              the executive summary / scope / overall risk rating.

Both paths return the same SecurityReport schema, so callers (the report
router) don't need to know or care which path ran.
"""
import json
import os
import logging
from typing import List, Dict, Tuple, Optional

from . import vectorstore, store, progress
from .config import settings
from engine import chat
from .reports.schema import SecurityReport
from .token_utils import count_tokens
from .ingestion import chunk_text
from . import metrics
from .errors import GenerationTruncated
from .prompt_budget import prompt_budget, est_tokens, CHARS_PER_TOKEN
from .structured import is_valid_mermaid

logger = logging.getLogger(__name__)

FRAMEWORK_PROBE_QUERIES = [
    "security vulnerability weakness misconfiguration",
    "access control authentication authorization",
    "encryption data protection secrets credentials",
    "network exposure firewall port service",
    "logging monitoring incident response",
]

# ---- Prompts ----------------------------------------------------------

FLAT_SYSTEM_PROMPT = """You are Fortis, a senior cybersecurity consultant. You will be \
given excerpts from a client's uploaded documents/configs/code plus relevant security \
framework controls. Produce a structured security assessment as JSON ONLY -- no prose \
outside the JSON, no markdown fences.

Respond with a single JSON object matching exactly this shape:
{
  "title": string,
  "client_context": string,
  "scope": string,
  "executive_summary": string,
  "overall_risk_rating": "Critical" | "High" | "Medium" | "Low" | "Informational",
  "recommendations_summary": [string],
  "findings": [
    {
      "title": string,
      "severity": "Critical" | "High" | "Medium" | "Low" | "Informational",
      "description": string,
      "evidence": string,
      "source_file": string or null,
      "framework": "NIST_CSF" | "OWASP_TOP10" | "CIS_CONTROLS" | null,
      "control_id": string or null,
      "remediation": string
    }
  ],
  "diagram": string or null
}

Rules:
- Output the fields in exactly the order shown. List findings from most to least severe and \
return at most 15 (merge or drop minor ones). Keep description, evidence and remediation to \
1-2 sentences each, so the JSON always completes.
- Base every finding strictly on the retrieved excerpts provided. Do not fabricate findings \
not supported by the evidence.
- If the material is entirely benign, it is valid to return zero findings and note that \
in the executive summary.
- Map to a framework control only when there's a clear match; otherwise use null.
- evidence must quote or closely paraphrase the specific excerpt that triggered the finding.
- diagram: include ONLY if the reviewed documents clearly describe a system architecture or \
data flow. Must be a simple mermaid flowchart TD or flowchart LR block source (no fences \
inside the JSON string, no @{...} shape syntax, quoted labels, under ~15 nodes). Otherwise null.
"""

MAP_SYSTEM_PROMPT = """You are Fortis, a senior cybersecurity consultant, reviewing ONE \
batch of excerpts from a single client document. You do not have the whole document or \
the client's other documents -- only what is given below. Extract candidate findings from \
THIS batch only. Do not attempt to write an executive summary or map to frameworks yet; \
that happens in a later step once all batches are combined.

Respond with a single JSON object matching exactly this shape:
{
  "key_points": [string],
  "findings": [
    {
      "title": string,
      "severity": "Critical" | "High" | "Medium" | "Low" | "Informational",
      "description": string,
      "evidence": string,
      "source_file": string
    }
  ]
}

Rules:
- Return at most 5 findings for this batch, most severe first. Keep description and evidence \
to 1-2 sentences each.
- Base findings strictly on the excerpts in this batch. Do not fabricate.
- key_points: 1-3 short bullet-style strings capturing what this batch covers, for use in \
a later per-file summary.
- If this batch is benign, return an empty findings list -- that is a valid and expected result.
"""

REDUCE_SYSTEM_PROMPT = """You are Fortis, a senior cybersecurity consultant. You have already \
reviewed a client's full document set in batches and extracted candidate findings from each \
batch. Your job now is to produce the FINAL structured security assessment: merge duplicate \
or overlapping candidate findings, discard any that are too vague or unsupported to state \
confidently, map each surviving finding to the most relevant framework control from the \
framework reference context provided (or null if no clear match), and write the executive \
summary, scope, client context, overall risk rating, and recommendations.

Respond with a single JSON object matching exactly this shape:
{
  "title": string,
  "client_context": string,
  "scope": string,
  "executive_summary": string,
  "overall_risk_rating": "Critical" | "High" | "Medium" | "Low" | "Informational",
  "recommendations_summary": [string],
  "findings": [
    {
      "title": string,
      "severity": "Critical" | "High" | "Medium" | "Low" | "Informational",
      "description": string,
      "evidence": string,
      "source_file": string or null,
      "framework": "NIST_CSF" | "OWASP_TOP10" | "CIS_CONTROLS" | null,
      "control_id": string or null,
      "remediation": string
    }
  ],
  "diagram": string or null
}

Rules:
- Output the fields in exactly the order shown. List findings from most to least severe and \
return at most 15 (merge or drop minor ones). Keep description, evidence and remediation to \
1-2 sentences each, so the JSON always completes.
- Every finding in your output must be traceable to at least one candidate finding you were given.
- Merge candidate findings that describe the same underlying issue (even across files) into \
one finding rather than repeating it.
- Add remediation advice for every finding -- the map step did not include this.
- Map to a framework control only when there's a clear match; otherwise use null.
- diagram: include ONLY if the reviewed documents clearly describe a system architecture or \
data flow. Must be a simple mermaid flowchart TD or flowchart LR block source (no fences \
inside the JSON string, no @{...} shape syntax, quoted labels, under ~15 nodes). Otherwise null.
"""


# Report calls ask for up to this many reply tokens; the prompt must leave room.
_REPORT_GEN_TOKENS = 3072
CONVERSATION_SOURCE = "conversation.txt"
_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3, "informational": 4, "info": 4}
_TRUNC_NOTE = "\n[... truncated to fit the model's context window ...]"


class MalformedModelOutput(ValueError):
    """The model answered, but not with usable JSON / schema. `detail` says what was wrong (it is fed back
    to the model on a retry and shown to the user); `raw` is the offending output, for diagnostics."""

    def __init__(self, message: str, detail: str = "", raw: str = ""):
        super().__init__(message)
        self.detail = detail or message
        self.raw = raw


def _report_gen_tokens() -> int:
    """Reply budget for report JSON: grows with the context window, because a
    full report is long and a reply cut off at the limit is unusable JSON."""
    if settings.report_max_tokens > 0:
        return settings.report_max_tokens
    return min(8192, max(_REPORT_GEN_TOKENS, settings.n_ctx // 4))


def _prompt_chars_budget(system_prompt: str) -> int:
    """Characters of user content that fit next to *system_prompt* and the
    reply inside the model window. Sizing matters: a prompt that overflows the
    window makes llama.cpp raise a ValueError, which used to be misreported as
    malformed JSON."""
    tokens = prompt_budget(settings.n_ctx, reserve=_report_gen_tokens()) - est_tokens(system_prompt) - 32
    return max(1500, tokens * CHARS_PER_TOKEN)


def _fit_batch_tokens(batch_tokens: int, system_prompt: str) -> int:
    """Clamp a map-batch size (count_tokens units) so one batch always fits."""
    return max(200, min(batch_tokens, _prompt_chars_budget(system_prompt) // 4 - 40))


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - len(_TRUNC_NOTE))].rstrip() + _TRUNC_NOTE


MAX_CANDIDATE_FINDINGS = 40


def _dedupe_findings(findings: List[Dict]) -> List[Dict]:
    """One candidate per normalised title, keeping the most severe."""
    import re
    best: Dict[str, Dict] = {}
    for f in findings:
        key = re.sub(r"[^a-z0-9]+", " ", str(f.get("title", "")).lower()).strip()
        if not key:
            continue
        rank = _SEVERITY_RANK.get(str(f.get("severity", "")).lower(), 5)
        if key not in best or rank < _SEVERITY_RANK.get(str(best[key].get("severity", "")).lower(), 5):
            best[key] = f
    return list(best.values())


def _fit_findings(findings: List[Dict], max_chars: int, max_items: int = MAX_CANDIDATE_FINDINGS) -> str:
    """Most severe findings first, as many as fit (and no more than max_items)."""
    ordered = sorted(_dedupe_findings(findings), key=lambda f: _SEVERITY_RANK.get(str(f.get("severity", "")).lower(), 5))
    ordered = ordered[:max_items]
    kept: List[Dict] = []
    used = 2
    for f in ordered:
        cost = len(json.dumps(f)) + 2
        if used + cost > max_chars:
            continue
        kept.append(f)
        used += cost
    return json.dumps(kept)


import re as _re
_CONVERSATION_RE = _re.compile(r"\b(conversation|chat|discussion|this thread|our talk)\b", _re.I)


def wants_conversation_report(focus_instructions: str) -> bool:
    """True for requests like 'make a report of this conversation'."""
    return bool(_CONVERSATION_RE.search(focus_instructions or ""))


def _conversation_chunks(engagement_id: str) -> List[str]:
    """The persisted chat as a pseudo-document, so Fortis can report on a
    conversation when no files have been uploaded."""
    try:
        history = store.get_chat_history(engagement_id)
    except KeyError:
        return []
    from .report_intent import detect_report_request
    lines = []
    for m in history:
        text = (m.get("content") or "").strip()
        if not text or text.startswith("⚠️"):
            continue  # error replies are not part of the discussion
        if m["role"] == "user" and detect_report_request(text):
            continue  # nor are the report requests themselves
        lines.append(f"{'Client' if m['role'] == 'user' else 'Fortis'}: {text}")
    text = "\n\n".join(lines)
    return chunk_text(text) if text.strip() else []


def _list_sources(engagement_id: str, conversation_only: bool = False) -> List[str]:
    if conversation_only and _conversation_chunks(engagement_id):
        return [CONVERSATION_SOURCE]
    files = vectorstore.list_engagement_files(engagement_id)
    if files:
        return files
    return [CONVERSATION_SOURCE] if _conversation_chunks(engagement_id) else []


def _get_chunks(engagement_id: str, filename: str) -> List[str]:
    if filename == CONVERSATION_SOURCE:
        return _conversation_chunks(engagement_id)
    return vectorstore.get_document_chunks(engagement_id, filename)


def _validation_reason(e: Exception) -> str:
    """Short, model-readable description of a pydantic validation failure."""
    try:
        errs = e.errors()                                        # type: ignore[attr-defined]
    except Exception:
        return str(e)[:200]
    missing = sorted({".".join(str(x) for x in err["loc"][:2]) for err in errs if err.get("type") == "missing"})
    invalid = sorted({".".join(str(x) for x in err["loc"][:3]) for err in errs if err.get("type") != "missing"})
    parts = []
    if missing:
        parts.append("missing required fields: " + ", ".join(missing[:8]))
    if invalid:
        parts.append("invalid values in: " + ", ".join(invalid[:8]))
    return "; ".join(parts) or str(e)[:200]


def _validate_report(data: Dict) -> SecurityReport:
    try:
        if data.pop("_recovered", False):
            data = _complete_recovered(data)
        return SecurityReport.model_validate(data)
    except ValueError as e:  # pydantic.ValidationError is a ValueError
        reason = _validation_reason(e)
        logger.warning("Report JSON failed schema validation: %s", reason)
        raise MalformedModelOutput("Analysis model returned malformed output. Try again.", detail=reason) from e


def _validate_map(data: Dict) -> Dict:
    """Map-step output only feeds the reduce step, so be lenient: keep what is well-formed, drop the rest."""
    findings = data.get("findings")
    points = data.get("key_points")
    return {
        "findings": [f for f in findings if isinstance(f, dict)] if isinstance(findings, list) else [],
        "key_points": [str(k) for k in points if isinstance(k, (str, int, float))] if isinstance(points, list) else [],
    }


def _salvage_report(data: Dict, reason: str) -> SecurityReport:
    """Last resort after every retry failed validation: if the model produced at least one complete finding, keep
    it and derive the missing summary fields (and say so) instead of throwing the whole report away."""
    if not isinstance(data, dict) or not isinstance(data.get("findings"), list):
        raise MalformedModelOutput("nothing to salvage", detail=reason)
    working = {k: v for k, v in data.items() if k != "_recovered"}
    working = _complete_recovered(working, cause=f"the model's output was incomplete ({reason})")
    if not working["findings"]:
        raise MalformedModelOutput("no complete finding to salvage", detail=reason)
    return SecurityReport.model_validate(working)


def _token_count(text: str) -> int:
    return count_tokens(text)


def _batch_chunks(chunks: List[str], max_tokens: int) -> List[List[str]]:
    """Groups consecutive chunks into batches that each fit under max_tokens."""
    batches: List[List[str]] = []
    current: List[str] = []
    current_tokens = 0
    for chunk in chunks:
        chunk_tokens = _token_count(chunk)
        if current and current_tokens + chunk_tokens > max_tokens:
            batches.append(current)
            current, current_tokens = [], 0
        current.append(chunk)
        current_tokens += chunk_tokens
    if current:
        batches.append(current)
    return batches


def _framework_context_block(max_chars: int = 0) -> str:
    seen: Dict[Tuple[str, str], Dict] = {}
    for q in FRAMEWORK_PROBE_QUERIES:
        for h in vectorstore.query_frameworks(q, top_k=2):
            meta = h["metadata"]
            seen[(meta["framework"], meta["control_id"])] = h

    parts = ["=== Framework reference controls ==="]
    used = len(parts[0])
    for (_, _), h in sorted(seen.items()):
        meta = h["metadata"]
        tag = f"{meta.get('framework')} {meta.get('control_id')}"
        version = meta.get("version")
        suffix = f" ({version})" if version else ""
        line = f"[{tag}{suffix}] {h['text']}"
        if max_chars and used + len(line) + 1 > max_chars:
            break
        parts.append(line)
        used += len(line) + 1
    return "\n".join(parts)


def _engagement_header(engagement_id: str) -> str:
    engagement = store.get_engagement(engagement_id)
    if not engagement:
        return ""
    return (
        f"=== Engagement ===\nClient: {engagement['client_name']}\n"
        f"Engagement: {engagement['name']}\n"
        f"Notes: {engagement.get('notes') or 'none'}\n\n"
    )


def _json_scan(prefix: str):
    """(inside_string, open_brackets) after reading *prefix*."""
    stack, in_str, esc = [], False, False
    for ch in prefix:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]" and stack:
            stack.pop()
    return in_str, stack


def _repair_truncated_json(text: str) -> Optional[Dict]:
    """Recover the complete part of a JSON object that was cut off mid-way by
    dropping the unfinished tail and closing what is still open. Returns None
    when nothing usable can be recovered."""
    import re
    text = re.sub(r"^```(?:json)?\s*", "", (text or "").strip())
    if not text.startswith("{"):
        return None
    # Cut only where a value is complete and nesting is shallow (top-level
    # members, or whole elements of a top-level array). Cutting inside a
    # nested object would keep a half-finished finding that fails validation.
    cuts = []
    stack, in_str, esc = [], False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
            if len(stack) <= 2:
                cuts.append(i + 1)
        elif ch == "," and len(stack) <= 2:
            cuts.append(i)
    for pos in sorted(set(cuts), reverse=True)[:400]:
        cand = text[:pos].rstrip().rstrip(",:").rstrip()
        in_str, stack = _json_scan(cand)
        if in_str:
            cand += '"'
        cand += "".join("}" if b == "{" else "]" for b in reversed(stack))
        try:
            data = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data:
            data["_recovered"] = True
            return data
    return None


def _first_sentence(text: str, limit: int = 160) -> str:
    text = " ".join(str(text or "").split())
    for end in (". ", "; "):
        i = text.find(end)
        if 0 < i < limit:
            return text[: i + 1]
    return text[:limit].rstrip()


def _complete_recovered(data: Dict, cause: str = "the model's output was cut off while writing this report") -> Dict:
    """Make a report that was cut off mid-generation usable: keep only findings
    that are complete, then derive the summary fields the model never reached.
    The executive summary says plainly that the list may be incomplete."""
    from .reports.schema import Finding
    good: List[Dict] = []
    dropped = 0
    for f in data.get("findings") or []:
        try:
            Finding.model_validate(f)
            good.append(f)
        except ValueError:
            dropped += 1
    data["findings"] = good
    counts: Dict[str, int] = {}
    for f in good:
        counts[f["severity"]] = counts.get(f["severity"], 0) + 1
    order = ["Critical", "High", "Medium", "Low", "Informational"]
    if data.get("overall_risk_rating") not in order:
        data["overall_risk_rating"] = next((s for s in order if counts.get(s)), "Informational")
    if not data.get("recommendations_summary"):
        top = sorted(good, key=lambda f: order.index(f["severity"]))[:5]
        data["recommendations_summary"] = [
            f"{f['title']}: {_first_sentence(f['remediation'])}" for f in top
        ] or ["No actionable recommendations were completed before the model's output ended."]
    data.setdefault("title", "Security Assessment")
    data.setdefault("client_context", "Material reviewed for this engagement (some report fields were derived because the model did not provide them).")
    data.setdefault("scope", "The uploaded material or conversation for this engagement.")
    note = (
        f" Note: {cause}, so it lists "
        f"{len(good)} complete finding(s) and other items may be missing"
        f"{f' ({dropped} unfinished item(s) were discarded)' if dropped else ''}."
    )
    data["executive_summary"] = (data.get("executive_summary") or "Summary of the findings below.").rstrip() + note
    return data


_MAX_ATTEMPTS = 3
_REPAIR_NOTE = (
    "\n\n=== Your previous answer was rejected ===\n{reason}\n"
    "Reply again with ONE complete JSON object that follows the schema exactly and contains every required field. "
    "No commentary."
)


def _reset_model_context() -> None:
    """Between retries, make sure no stale model state can repeat the failure."""
    try:
        from engine import reset_context
        reset_context()
    except Exception:
        pass


def _write_diagnostic(label: str, attempts: List[Dict], reason: str) -> str:
    """Save what went wrong (model output excerpts, not prompts) so a failure can be explained afterwards."""
    import datetime
    path = os.path.join(settings.diagnostics_dir, "last_failure.json")
    try:
        last = metrics.recorder.recent(1)
        cfg = {"model": last[0].model, "backend": last[0].backend, "n_gpu_layers": last[0].n_gpu_layers} if last else {}
        os.makedirs(settings.diagnostics_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"time": datetime.datetime.now().isoformat(timespec="seconds"), "stage": label, "reason": reason,
                       "n_ctx": settings.n_ctx, "report_tokens": _report_gen_tokens(), **cfg, "attempts": attempts},
                      f, indent=2)
        return path
    except OSError:
        return ""


async def _call_json(system_prompt: str, user_content: str, validate=None, salvage=None, label: str = "analysis"):
    """Ask the model for JSON until it is usable, with the retries that actually have a chance of working:

      attempt 1  JSON-grammar output, temperature 0.1
      attempt 2  clean model context, temperature 0.3, and the previous problem described back to the model
      attempt 3  clean context again, grammar OFF (free-form JSON), same feedback

    `validate` runs INSIDE the loop, so a response that is valid JSON but breaks the schema (missing fields) is
    retried too, instead of failing at once. After the last attempt `salvage` may rescue a partial result.
    Engine errors (context overflow, model not loaded, busy) propagate unchanged: retrying cannot fix them and
    relabelling them "malformed" hid the real cause."""
    gen = _report_gen_tokens()
    grew = False
    note = ""
    reason = "the model returned nothing usable"
    last_data = None
    attempts: List[Dict] = []
    attempt = 1
    while attempt <= _MAX_ATTEMPTS:
        temperature = 0.1 if attempt == 1 else 0.3
        use_grammar = False if attempt == _MAX_ATTEMPTS else None
        data = None
        raw = ""
        try:
            data = await _call_json_once(system_prompt, user_content + note, gen, temperature, use_grammar)
        except GenerationTruncated as e:
            repaired = _repair_truncated_json(e.partial)
            if repaired is not None:
                logger.warning("Report was cut off at %d tokens; recovered the complete part", e.limit)
                data = repaired
            else:
                room = settings.n_ctx - est_tokens(system_prompt + user_content) - 128
                bigger = min(gen * 2, room)
                if not grew and bigger > gen:
                    logger.warning("Reply cut off at %d tokens; retrying with %d", gen, bigger)
                    grew, gen = True, bigger
                    continue                      # a bigger budget is not a failed attempt
                raise MalformedModelOutput(
                    f"The report was cut off at the model's {gen}-token output limit. "
                    "Raise FORTIS_N_CTX or FORTIS_REPORT_MAX_TOKENS, or upload less at once.")
        except MalformedModelOutput as e:
            reason, raw = e.detail, e.raw
            logger.warning("Attempt %d/%d: unusable output (%s)", attempt, _MAX_ATTEMPTS, reason)

        if data is not None:
            last_data = data
            try:
                return validate(data) if validate else data
            except MalformedModelOutput as e:
                reason = e.detail
                logger.warning("Attempt %d/%d: output failed validation (%s)", attempt, _MAX_ATTEMPTS, reason)
        attempts.append({"attempt": attempt, "temperature": temperature, "grammar": use_grammar is not False,
                         "reason": reason, "raw_len": len(raw), "raw_head": raw[:300], "raw_tail": raw[-300:]})
        if attempt < _MAX_ATTEMPTS:
            _reset_model_context()
            note = _REPAIR_NOTE.format(reason=reason[:300])
        attempt += 1

    if salvage is not None and last_data is not None:
        try:
            result = salvage(last_data, reason)
            logger.warning("All %d attempts were rejected (%s); salvaged a partial result", _MAX_ATTEMPTS, reason)
            return result
        except Exception:
            pass
    path = _write_diagnostic(label, attempts, reason)
    logger.error("Model output rejected after %d attempts: %s", _MAX_ATTEMPTS, reason)
    where = f" Details were saved to {path}." if path else ""
    raise MalformedModelOutput(f"Analysis model returned malformed output. Try again. (Reason: {reason}.{where})", detail=reason)


async def _call_json_once(system_prompt: str, user_content: str, max_tokens: Optional[int] = None,
                          temperature: float = 0.1, use_grammar: Optional[bool] = None) -> Dict:
    extra = {} if use_grammar is None else {"use_grammar": use_grammar}
    raw = await chat(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
        temperature=temperature,
        json_mode=True,
        max_tokens=max_tokens,
        **extra,
    )
    if not (raw or "").strip():
        raise MalformedModelOutput("empty response", detail="the model returned an empty response", raw=raw or "")
    try:
        data = _parse_json_response(raw)
    except json.JSONDecodeError as e:
        logger.warning("Unparseable model output (%d chars). head=%r ... tail=%r", len(raw), raw[:200], raw[-200:])
        raise MalformedModelOutput(str(e), detail=f"the output was not valid JSON ({str(e)[:80]})", raw=raw) from e
    if not isinstance(data, dict):
        raise MalformedModelOutput("JSON root is not an object", detail="the JSON root was not an object", raw=raw)
    return data


def _parse_json_response(text: str) -> Dict:
    import re
    pattern = r"```(?:json)?\s*(.*?)\s*```"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        text = re.sub(r",(\s*[}\]])", r"\1", text)
        data = json.loads(text)
    if "diagram" in data and data["diagram"] is not None:
        if not is_valid_mermaid(data["diagram"]):
            logger.warning("Invalid mermaid diagram in LLM response; setting to None")
            data["diagram"] = None
    return data


# ---- Flat path (small engagements) --------------------------------------

async def _generate_flat(engagement_id: str, focus_instructions: str) -> SecurityReport:
    filenames = _list_sources(engagement_id, wants_conversation_report(focus_instructions))
    parts = ["=== Uploaded document excerpts ==="]
    for filename in filenames:
        for i, chunk in enumerate(_get_chunks(engagement_id, filename)):
            parts.append(f"[{filename} — chunk {i}]\n{chunk}")
    docs_text = "\n\n".join(parts)

    budget = _prompt_chars_budget(FLAT_SYSTEM_PROMPT)
    header = _engagement_header(engagement_id)
    focus = f"=== Additional client instructions ===\n{focus_instructions}" if focus_instructions else ""
    framework = _framework_context_block(max_chars=int(budget * 0.25))
    docs_budget = budget - len(header) - len(framework) - len(focus) - 40
    if len(docs_text) > docs_budget:
        logger.info("Flat pass would overflow the context window (%d > %d chars); using map-reduce",
                    len(docs_text), docs_budget)
        return await _generate_map_reduce(engagement_id, focus_instructions)

    user_content = header + docs_text + "\n\n" + framework
    if focus:
        user_content += "\n\n" + focus

    return await _call_json(FLAT_SYSTEM_PROMPT, user_content, validate=_validate_report,
                            salvage=_salvage_report, label="report (single pass)")


# ---- Map-reduce path (large engagements) ---------------------------------

def _effective_batch_tokens() -> int:
    if settings.engine_slow_backend:
        return settings.map_batch_tokens * 2
    return settings.map_batch_tokens


def _plan_map_batches(engagement_id: str, filenames: List[str], max_tokens: int) -> List[Tuple[str, List[List[str]]]]:
    """Pre-plans every file's batches once so progress totals are exact and
    slow backends can use fewer, larger LLM calls."""
    plan: List[Tuple[str, List[List[str]]]] = []
    for filename in filenames:
        chunks = _get_chunks(engagement_id, filename)
        plan.append((filename, _batch_chunks(chunks, max_tokens)))
    return plan

async def _map_document(filename: str, batches: List[List[str]]) -> Tuple[List[Dict], List[str]]:
    all_findings: List[Dict] = []
    all_key_points: List[str] = []

    for batch_num, batch in enumerate(batches, start=1):
        content = f"=== {filename} (batch {batch_num}/{len(batches)}) ===\n\n" + "\n\n".join(batch)
        data = await _call_json(MAP_SYSTEM_PROMPT, content, validate=_validate_map, label=f"report (batch {batch_num})")
        for finding in data["findings"]:
            finding.setdefault("source_file", filename)
            all_findings.append(finding)
        all_key_points.extend(data["key_points"])
        progress.advance(detail=f"{filename} batch {batch_num}/{len(batches)}")

    return all_findings, all_key_points


async def _generate_map_reduce(engagement_id: str, focus_instructions: str) -> SecurityReport:
    filenames = _list_sources(engagement_id, wants_conversation_report(focus_instructions))
    batch_tokens = _fit_batch_tokens(_effective_batch_tokens(), MAP_SYSTEM_PROMPT)
    plan = _plan_map_batches(engagement_id, filenames, batch_tokens)

    progress.start(
        total=sum(len(batches) for _, batches in plan) + 1,
        detail=f"{sum(len(b) for _, b in plan)} batches across {len(filenames)} file(s)",
    )

    all_candidate_findings: List[Dict] = []
    file_summaries: List[str] = []

    for filename, batches in plan:
        findings, key_points = await _map_document(filename, batches)
        all_candidate_findings.extend(findings)
        if key_points:
            file_summaries.append(f"{filename}: " + "; ".join(key_points))

    progress.update(done=progress.snapshot()["total"] - 1, stage="reduce", detail="Merging candidate findings")

    # The reduce prompt grows with every finding, so share the window between
    # its parts instead of letting it overflow: summaries 20%, framework 20%,
    # findings get the rest (most severe first).
    budget = _prompt_chars_budget(REDUCE_SYSTEM_PROMPT)
    header = _engagement_header(engagement_id)
    focus = f"=== Additional client instructions ===\n{focus_instructions}" if focus_instructions else ""
    summaries = _truncate("=== Per-file summaries ===\n" + "\n".join(file_summaries), int(budget * 0.2))
    framework = _framework_context_block(max_chars=int(budget * 0.2))
    findings_budget = budget - len(header) - len(summaries) - len(framework) - len(focus) - 120
    findings_text = _fit_findings(all_candidate_findings, max(500, findings_budget))

    reduce_parts = [header, summaries,
                    "=== Candidate findings extracted from all batches ===\n" + findings_text,
                    framework]
    if focus:
        reduce_parts.append(focus)

    user_content = "\n\n".join(reduce_parts)
    return await _call_json(REDUCE_SYSTEM_PROMPT, user_content, validate=_validate_report,
                            salvage=_salvage_report, label="report (merge step)")


# ---- Entry point ----------------------------------------------------------

async def generate_security_report(engagement_id: str, focus_instructions: str = "") -> SecurityReport:
    try:
        report = await _generate_security_report_inner(engagement_id, focus_instructions)
    except Exception:
        progress.fail()
        raise
    progress.finish()
    return report


async def _generate_security_report_inner(engagement_id: str, focus_instructions: str = "") -> SecurityReport:
    filenames = _list_sources(engagement_id, wants_conversation_report(focus_instructions))
    if not filenames:
        raise ValueError(
            "No documents have been uploaded for this engagement yet. "
            "Upload a file, or chat with Fortis first and I can report on the conversation."
        )

    total_tokens = 0
    for filename in filenames:
        for chunk in _get_chunks(engagement_id, filename):
            total_tokens += _token_count(chunk)

    if total_tokens <= settings.hierarchical_threshold_tokens:
        logger.info(
            "Engagement %s: %d tokens <= threshold, using flat analysis pass",
            engagement_id, total_tokens,
        )
        progress.start(total=1, detail="Single-pass analysis")
        return await _generate_flat(engagement_id, focus_instructions)

    logger.info(
        "Engagement %s: %d tokens > threshold, using map-reduce analysis pipeline",
        engagement_id, total_tokens,
    )
    return await _generate_map_reduce(engagement_id, focus_instructions)
