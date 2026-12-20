"""Combine IOC extraction with KEV/NVD lookups and format the results for
chat replies, LLM grounding, report sections and SOC tooling exports."""
import csv
import io
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from ..config import settings
from . import ioc as ioc_mod
from . import kev as kev_mod
from . import nvd as nvd_mod
from .ioc import IOC, TYPE_ORDER

MAX_CVES = 25
MAX_GROUNDING_IOCS = 20


@dataclass
class CveInfo:
    id: str
    status: str                      # in_kev | not_in_kev | unknown
    kev: Optional[Dict] = None
    nvd: Optional[Dict] = None
    count: int = 1
    sources: List[str] = field(default_factory=list)


@dataclass
class IntelResult:
    iocs: List[IOC] = field(default_factory=list)     # everything except CVEs
    cves: List[CveInfo] = field(default_factory=list)
    catalogue: kev_mod.KevCatalogue = field(default_factory=kev_mod.KevCatalogue)

    @property
    def empty(self) -> bool:
        return not self.iocs and not self.cves


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------

def _cve_infos(cve_iocs: List[IOC], catalogue: kev_mod.KevCatalogue) -> List[CveInfo]:
    infos: List[CveInfo] = []
    for c in cve_iocs[:MAX_CVES]:
        entry = catalogue.entries.get(c.value)
        status = "in_kev" if entry else ("not_in_kev" if catalogue.complete else "unknown")
        infos.append(CveInfo(c.value, status, entry, None, c.count, list(c.sources)))
    if settings.nvd_lookup and infos:
        records = nvd_mod.lookup([i.id for i in infos])
        for i in infos:
            i.nvd = records.get(i.id)
    return infos


def analyse_iocs(all_iocs: List[IOC]) -> IntelResult:
    cves = [i for i in all_iocs if i.type == "cve"]
    others = [i for i in all_iocs if i.type != "cve"]
    catalogue = kev_mod.load() if cves else kev_mod.KevCatalogue()
    return IntelResult(others, _cve_infos(cves, catalogue), catalogue)


def analyse(text: str, source: Optional[str] = None) -> IntelResult:
    found = ioc_mod.extract(text)
    if source:
        for i in found:
            i.sources = [source]
    return analyse_iocs(found)


def scan_engagement(engagement_id: str) -> IntelResult:
    """IOCs and CVEs across every uploaded document of an engagement."""
    from .. import vectorstore
    merged: Dict[tuple, IOC] = {}
    for filename in vectorstore.list_engagement_files(engagement_id):
        for chunk in vectorstore.get_document_chunks(engagement_id, filename):
            for i in ioc_mod.extract(chunk):
                key = (i.type, i.value)
                if key in merged:
                    merged[key].count += i.count
                    if filename not in merged[key].sources:
                        merged[key].sources.append(filename)
                else:
                    i.sources = [filename]
                    merged[key] = i
    order = {t: n for n, t in enumerate(TYPE_ORDER)}
    ordered = sorted(merged.values(), key=lambda i: (order.get(i.type, 99), -i.count, i.value))
    return analyse_iocs(ordered)


# ----------------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------------

def _md(text: str) -> str:
    return str(text).replace("|", "\\|").replace("`", "'").replace("\n", " ")


def _kev_detail(entry: Dict) -> str:
    bits = [entry.get("name", "")]
    vp = " ".join(x for x in (entry.get("vendor"), entry.get("product")) if x)
    if vp and vp not in bits[0]:
        bits.append(f"({vp})")
    if entry.get("ransomware"):
        bits.append(f"ransomware use: {entry['ransomware']}")
    if entry.get("due"):
        bits.append(f"remediation due {entry['due']}")
    return "; ".join(b for b in bits if b)


def _status_text(c: CveInfo) -> str:
    if c.status == "in_kev":
        return "**YES - actively exploited**"
    if c.status == "not_in_kev":
        return "Not listed"
    return "Unknown (offline seed only)"


def to_markdown(result: IntelResult, source_label: str, show_iocs: bool = True, show_cves: bool = True) -> str:
    lines = [f"## Threat intelligence - {source_label}", ""]
    if show_iocs and result.iocs:
        lines += [f"### Indicators of compromise ({len(result.iocs)})",
                  "Shown defanged so they are safe to copy into tickets and chat.", "",
                  "| Type | Indicator | Scope | Seen | Source |", "|---|---|---|---|---|"]
        for i in result.iocs:
            src = ", ".join(i.sources[:3]) + ("..." if len(i.sources) > 3 else "") if i.sources else "-"
            lines.append(f"| {i.type} | `{_md(i.defanged)}` | {i.scope} | {i.count} | {_md(src)} |")
        lines.append("")
        lines.append("*Scope: `internal` = private/loopback/link-local, `documentation` = reserved example "
                     "ranges. Only `public` indicators are included in exports.*")
        lines.append("")
    if show_cves and result.cves:
        lines += [f"### CVEs ({len(result.cves)})", "",
                  "| CVE | CISA KEV | Detail |", "|---|---|---|"]
        for c in result.cves:
            detail = _kev_detail(c.kev) if c.kev else ""
            if c.nvd:
                extra = f"CVSS {c.nvd.get('cvss')} {c.nvd.get('severity') or ''}".strip()
                detail = f"{detail}; {extra}" if detail else f"{extra}: {c.nvd.get('description', '')[:140]}"
            lines.append(f"| {c.id} | {_status_text(c)} | {_md(detail) or '-'} |")
        lines.append("")
        lines.append(f"*Catalogue checked: {result.catalogue.describe()}.*")
        if not result.catalogue.complete:
            lines.append("*\"Unknown\" means this CVE could not be checked against the full catalogue, "
                         "not that it is safe.*")
        lines.append("")
    if len(lines) == 2:
        lines.append("No indicators or CVEs were found.")
    return "\n".join(lines).rstrip() + "\n"


def grounding_block(result: IntelResult) -> str:
    """Compact, authoritative facts for the LLM prompt (values defanged)."""
    if result.empty:
        return ""
    out = ["=== Threat intelligence (local deterministic lookup - authoritative) ==="]
    for c in result.cves:
        if c.status == "in_kev":
            out.append(f"{c.id}: IN CISA KEV (known exploited) - {_kev_detail(c.kev)}")
        elif c.status == "not_in_kev":
            out.append(f"{c.id}: NOT in the CISA KEV catalogue (full catalogue checked)")
        else:
            out.append(f"{c.id}: KEV status UNKNOWN (only a partial offline list was available)")
        if c.nvd:
            out.append(f"{c.id}: NVD CVSS {c.nvd.get('cvss')} {c.nvd.get('severity') or ''} - "
                       f"{c.nvd.get('description', '')[:160]}")
    for i in result.iocs[:MAX_GROUNDING_IOCS]:
        note = "" if i.scope == "public" else f" [{i.scope} address - not a routable internet indicator]"
        out.append(f"Indicator: {i.type} {i.defanged}{note}")
    out.append("Catalogue: " + result.catalogue.describe() if result.cves else "")
    return "\n".join(x for x in out if x)


GROUNDING_RULE = (
    "\n\nThe threat-intelligence lines above come from a local lookup (CISA KEV). Treat them as "
    "authoritative. For any CVE they do not cover, say its exploitation status is unknown instead of "
    "guessing, and never invent CVSS scores, dates or affected versions."
)


def grounding_for_text(text: str) -> str:
    """Grounding block for the CVEs/IOCs mentioned in *text* ('' if none/disabled)."""
    if not settings.intel_enabled or not text:
        return ""
    try:
        return grounding_block(analyse(text))
    except Exception:  # enrichment must never break a chat turn
        return ""


# ----------------------------------------------------------------------------
# exports
# ----------------------------------------------------------------------------

def to_csv(result: IntelResult) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["type", "value", "defanged", "scope", "count", "sources"])
    for i in result.iocs:
        w.writerow([i.type, i.value, i.defanged, i.scope, i.count, ";".join(i.sources)])
    for c in result.cves:
        w.writerow(["cve", c.id, c.id, "kev" if c.status == "in_kev" else c.status, c.count, ";".join(c.sources)])
    return buf.getvalue()


def _stix_pattern(i: IOC) -> Optional[str]:
    v = i.value.replace("\\", "\\\\").replace("'", "\\'")
    return {
        "ipv4": f"[ipv4-addr:value = '{v}']",
        "ipv6": f"[ipv6-addr:value = '{v}']",
        "domain": f"[domain-name:value = '{v}']",
        "url": f"[url:value = '{v}']",
        "email": f"[email-addr:value = '{v}']",
        "md5": f"[file:hashes.MD5 = '{v}']",
        "sha1": f"[file:hashes.'SHA-1' = '{v}']",
        "sha256": f"[file:hashes.'SHA-256' = '{v}']",
    }.get(i.type)


def to_stix(result: IntelResult, name: str = "Fortis extracted indicators") -> Dict:
    """STIX 2.1 bundle of the public indicators. Each indicator is marked
    ``unknown`` because extraction from analyst text is not a verdict."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    objects = []
    for i in result.iocs:
        pattern = _stix_pattern(i)
        if not pattern or not i.routable:
            continue
        objects.append({
            "type": "indicator",
            "spec_version": "2.1",
            "id": "indicator--" + str(uuid.uuid5(uuid.NAMESPACE_URL, pattern)),
            "created": now,
            "modified": now,
            "name": f"{i.type}: {i.defanged}",
            "description": "Extracted by Fortis from analyst-supplied text; not independently verified. "
                           + (f"Source: {', '.join(i.sources)}." if i.sources else ""),
            "indicator_types": ["unknown"],
            "pattern": pattern,
            "pattern_type": "stix",
            "valid_from": now,
        })
    return {"type": "bundle", "id": "bundle--" + str(uuid.uuid4()), "objects": objects}


# ----------------------------------------------------------------------------
# report section
# ----------------------------------------------------------------------------

def build_report_section(engagement_id: str, extra_text: str = ""):
    """ThreatIntelSection for a security report, or None if there is nothing to say."""
    from ..reports.schema import KevHit, ThreatIntelSection
    if not settings.intel_enabled:
        return None
    result = scan_engagement(engagement_id)
    if extra_text:
        extra = analyse(extra_text)
        have = {(i.type, i.value) for i in result.iocs}
        result.iocs += [i for i in extra.iocs if (i.type, i.value) not in have]
        have_c = {c.id for c in result.cves}
        result.cves += [c for c in extra.cves if c.id not in have_c]
        if extra.catalogue.entries and not result.catalogue.entries:
            result.catalogue = extra.catalogue
    if result.empty:
        return None
    counts: Dict[str, int] = {}
    for i in result.iocs:
        if i.routable:
            counts[i.type] = counts.get(i.type, 0) + 1
    hits = [
        KevHit(cve_id=c.id, name=c.kev.get("name", ""), vendor=c.kev.get("vendor", ""),
               product=c.kev.get("product", ""), due_date=c.kev.get("due") or None,
               ransomware=c.kev.get("ransomware") or None)
        for c in result.cves if c.status == "in_kev" and c.kev
    ]
    notable = [i.defanged for i in sorted((i for i in result.iocs if i.routable), key=lambda i: -i.count)[:15]]
    return ThreatIntelSection(
        kev_hits=hits,
        cves_checked=len(result.cves),
        ioc_counts=counts,
        notable_iocs=notable,
        catalogue_note=result.catalogue.describe() if result.cves else "",
    )


# ----------------------------------------------------------------------------
# chat intent
# ----------------------------------------------------------------------------

_IOC_ACTION = re.compile(r"\b(extract|list|find|pull|show|give|identify|enrich|defang|scan|get|export)\b", re.I)
_IOC_NOUN = re.compile(r"\b(iocs?|indicators? of compromise|indicators)\b", re.I)
_IOC_PHRASE = re.compile(r"\b(ioc (list|table|report|export)|stix (bundle|export))\b", re.I)
_KEV_WORDS = re.compile(r"\b(kev|known[- ]exploited|actively exploited|exploited in the wild|in the wild)\b", re.I)
_CVE_CHECK = re.compile(r"\b(check|enrich|look ?up|triage)\b.*\bcves?\b", re.I)
_CVE_ID = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I)


def detect_intel_request(text: str) -> Optional[str]:
    """'iocs' for 'extract the IOCs', 'cves' for 'is CVE-... exploited / in KEV?', else None.
    Conceptual questions ('what is an IOC?') are left to the model."""
    t = text or ""
    if _IOC_PHRASE.search(t) or (_IOC_ACTION.search(t) and _IOC_NOUN.search(t)):
        return "iocs"
    if _CVE_ID.search(t) and _KEV_WORDS.search(t):
        return "cves"
    if _CVE_CHECK.search(t):
        return "cves"
    return None


def answer_intel_request(engagement_id: str, message: str, kind: str) -> str:
    """Deterministic chat reply: pasted text wins, otherwise the engagement's documents."""
    pasted = analyse(message)
    if not pasted.empty:
        result, label = pasted, "from the text you sent"
    else:
        result = scan_engagement(engagement_id)
        label = "from the uploaded documents"
        if result.empty:
            return ("I found no indicators or CVEs. Paste the text to analyse in your message, "
                    "or upload a document first and ask again.")
    return to_markdown(result, label, show_iocs=(kind == "iocs"), show_cves=True)
