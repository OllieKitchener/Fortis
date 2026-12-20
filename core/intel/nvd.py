"""Optional NVD enrichment (CVSS score + description) for CVE IDs.

OFF by default (FORTIS_NVD_LOOKUP=1 to enable): each lookup sends the CVE ID to
nvd.nist.gov. Results are cached on disk. Without an API key NVD allows about
5 requests per 30 s, so only a few IDs are looked up per call; the rest are
reported as "not looked up" rather than blocking the chat.
"""
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

from ..config import settings

logger = logging.getLogger(__name__)
_NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"


def _cache_path() -> str:
    return os.path.join(settings.intel_dir, "nvd_cache.json")


def _load_cache() -> Dict[str, Dict]:
    try:
        with open(_cache_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_cache(cache: Dict[str, Dict]) -> None:
    try:
        os.makedirs(settings.intel_dir, exist_ok=True)
        with open(_cache_path(), "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except OSError:
        pass


def _fetch(cve_id: str, timeout: int = 8) -> Dict:
    url = f"{_NVD_URL}?{urllib.parse.urlencode({'cveId': cve_id})}"
    headers = {"User-Agent": "Fortis-ThreatIntel/1.0"}
    if settings.nvd_api_key:
        headers["apiKey"] = settings.nvd_api_key
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read().decode("utf-8"))


def parse(data: Dict) -> Optional[Dict]:
    """Compact an NVD 2.0 response for one CVE; None if it has no record."""
    vulns = data.get("vulnerabilities") or []
    if not vulns:
        return None
    cve = vulns[0].get("cve", {})
    desc = next((d.get("value", "") for d in cve.get("descriptions", []) if d.get("lang") == "en"), "")
    score = severity = None
    for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        metrics = (cve.get("metrics") or {}).get(key) or []
        if metrics:
            m = metrics[0]
            cd = m.get("cvssData", {})
            score = cd.get("baseScore")
            severity = cd.get("baseSeverity") or m.get("baseSeverity")
            break
    return {"description": desc[:400], "cvss": score, "severity": severity, "published": cve.get("published", "")}


def lookup(cve_ids: List[str]) -> Dict[str, Optional[Dict]]:
    """CVE ID -> compact NVD record (or None). Empty when the feature is off."""
    if not (settings.nvd_lookup and settings.intel_online):
        return {}
    cache = _load_cache()
    budget = 10 if settings.nvd_api_key else 3
    out: Dict[str, Optional[Dict]] = {}
    for cve in cve_ids:
        if cve in cache:
            out[cve] = cache[cve]
            continue
        if budget <= 0:
            continue                      # not looked up this time
        budget -= 1
        try:
            rec = parse(_fetch(cve))
        except Exception as e:
            logger.warning("NVD lookup failed for %s: %s", cve, e)
            continue
        cache[cve] = rec
        out[cve] = rec
        time.sleep(0.2 if settings.nvd_api_key else 1.0)
    _save_cache(cache)
    return out
