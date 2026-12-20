"""Plain-text lines for the Threat Intelligence section, shared by the DOCX,
PDF and PPTX renderers so all three say exactly the same thing."""
from typing import List

from .schema import ThreatIntelSection

TITLE = "Threat Intelligence Enrichment"


def has_content(ti) -> bool:
    return bool(ti and (ti.kev_hits or ti.ioc_counts or ti.cves_checked))


def lines(ti: ThreatIntelSection) -> List[str]:
    out: List[str] = []
    if ti.kev_hits:
        out.append(f"{len(ti.kev_hits)} of {ti.cves_checked} referenced CVE(s) are in CISA's Known "
                   "Exploited Vulnerabilities catalogue (actively exploited - prioritise these):")
        for h in ti.kev_hits:
            bits = [h.cve_id, h.name]
            if h.ransomware:
                bits.append(f"ransomware use: {h.ransomware}")
            if h.due_date:
                bits.append(f"remediation due {h.due_date}")
            out.append(" - ".join(b for b in bits if b))
    elif ti.cves_checked:
        out.append(f"{ti.cves_checked} CVE(s) referenced; none matched the KEV catalogue that was checked.")
    if ti.ioc_counts:
        out.append("Indicators found in the reviewed material (public only): "
                   + ", ".join(f"{n} {k}" for k, n in sorted(ti.ioc_counts.items())) + ".")
    if ti.notable_iocs:
        out.append("Notable indicators (defanged): " + "; ".join(ti.notable_iocs))
    if ti.catalogue_note:
        out.append("Catalogue: " + ti.catalogue_note + ".")
    return out
