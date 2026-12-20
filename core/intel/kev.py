"""CISA Known Exploited Vulnerabilities (KEV) catalogue.

Source order: fresh local cache -> live download -> stale cache -> bundled seed.
Only the seed is incomplete, so "not found" is only reported as *not in KEV*
when the catalogue is complete (cache or live); with the seed the honest
answer is "unknown".

Privacy: the download is an unauthenticated GET of a public file; no user
data leaves the machine. FORTIS_INTEL_ONLINE=0 disables it entirely.
"""
import json
import logging
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Optional

from ..config import settings

logger = logging.getLogger(__name__)

_SEED_PATH = os.path.join(os.path.dirname(__file__), "data", "kev_seed.json")
_FAIL_BACKOFF_S = 900          # after a failed download, do not retry for 15 min
_state: Dict = {"catalogue": None, "last_fail": 0.0}
_lock = threading.Lock()


@dataclass
class KevCatalogue:
    entries: Dict[str, Dict] = field(default_factory=dict)
    source: str = "none"       # live | cache | stale-cache | seed | none
    fetched_at: Optional[str] = None
    version: Optional[str] = None

    @property
    def complete(self) -> bool:
        return self.source in ("live", "cache", "stale-cache")

    def describe(self) -> str:
        n = len(self.entries)
        if self.source == "live":
            return f"CISA KEV live download ({n} entries, fetched {self.fetched_at})"
        if self.source in ("cache", "stale-cache"):
            stale = " - STALE, could not refresh" if self.source == "stale-cache" else ""
            return f"CISA KEV local cache ({n} entries, fetched {self.fetched_at}{stale})"
        if self.source == "seed":
            return (f"bundled offline seed ({n} well-known entries only; NOT the full catalogue - "
                    "refresh when online for a complete answer)")
        return "no KEV data available"


def _cache_path() -> str:
    return os.path.join(settings.intel_dir, "kev.json")


def parse_feed(data: Dict) -> Dict[str, Dict]:
    """Compact the CISA feed: {"vulnerabilities": [{"cveID": ..., ...}]}."""
    out: Dict[str, Dict] = {}
    for v in data.get("vulnerabilities", []):
        cve = str(v.get("cveID", "")).upper()
        if not cve:
            continue
        out[cve] = {
            "name": v.get("vulnerabilityName", ""),
            "vendor": v.get("vendorProject", ""),
            "product": v.get("product", ""),
            "added": v.get("dateAdded", ""),
            "due": v.get("dueDate", ""),
            "ransomware": v.get("knownRansomwareCampaignUse", ""),
            "action": (v.get("requiredAction", "") or "")[:300],
        }
    return out


def _fetch(url: str, timeout: int = 8) -> Dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Fortis-ThreatIntel/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https URL from settings
        return json.loads(resp.read().decode("utf-8"))


def _read_cache() -> Optional[Dict]:
    try:
        with open(_cache_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_cache(entries: Dict[str, Dict], version: Optional[str]) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    try:
        os.makedirs(settings.intel_dir, exist_ok=True)
        with open(_cache_path(), "w", encoding="utf-8") as f:
            json.dump({"fetched_at": stamp, "version": version, "entries": entries}, f)
    except OSError as e:
        logger.warning("Could not write KEV cache: %s", e)
    return stamp


def _seed() -> KevCatalogue:
    try:
        with open(_SEED_PATH, encoding="utf-8") as f:
            return KevCatalogue(json.load(f).get("entries", {}), "seed")
    except (OSError, ValueError):
        return KevCatalogue()


def load(force_refresh: bool = False) -> KevCatalogue:
    """Best available catalogue. Never raises; never blocks for long."""
    with _lock:
        now = time.time()
        cached = _read_cache()
        ttl_s = settings.kev_ttl_hours * 3600
        cache_age = (now - os.path.getmtime(_cache_path())) if cached and os.path.exists(_cache_path()) else None

        if cached and not force_refresh and cache_age is not None and cache_age < ttl_s:
            return KevCatalogue(cached.get("entries", {}), "cache", cached.get("fetched_at"), cached.get("version"))

        if settings.intel_online and (force_refresh or now - _state["last_fail"] > _FAIL_BACKOFF_S):
            try:
                feed = _fetch(settings.kev_url)
                entries = parse_feed(feed)
                if entries:
                    stamp = _write_cache(entries, feed.get("catalogVersion"))
                    return KevCatalogue(entries, "live", stamp, feed.get("catalogVersion"))
                raise ValueError("feed contained no vulnerabilities")
            except Exception as e:
                _state["last_fail"] = now
                logger.warning("KEV download failed (%s); falling back", e)

        if cached and cached.get("entries"):
            return KevCatalogue(cached["entries"], "stale-cache", cached.get("fetched_at"), cached.get("version"))
        return _seed()


def lookup(cve_id: str, catalogue: Optional[KevCatalogue] = None) -> Optional[Dict]:
    cat = catalogue or load()
    return cat.entries.get(cve_id.upper())
