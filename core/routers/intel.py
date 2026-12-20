"""Threat-intelligence API: extraction, enrichment and SOC-tool exports."""
import asyncio
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .. import store
from ..intel import enrich, kev

router = APIRouter(prefix="/intel", tags=["intel"])


class ExtractRequest(BaseModel):
    text: str


def _require_engagement(engagement_id: str) -> None:
    if not store.get_engagement(engagement_id):
        raise HTTPException(404, f"Engagement '{store.clean(engagement_id)}' not found.")


def _as_json(result: enrich.IntelResult) -> dict:
    return {
        "iocs": [
            {"type": i.type, "value": i.value, "defanged": i.defanged, "scope": i.scope,
             "count": i.count, "sources": i.sources, "context": i.context}
            for i in result.iocs
        ],
        "cves": [
            {"id": c.id, "status": c.status, "kev": c.kev, "nvd": c.nvd, "count": c.count, "sources": c.sources}
            for c in result.cves
        ],
        "catalogue": {
            "source": result.catalogue.source,
            "entries": len(result.catalogue.entries),
            "complete": result.catalogue.complete,
            "description": result.catalogue.describe(),
        },
    }


@router.post("/extract")
async def extract(req: ExtractRequest):
    """Extract and enrich IOCs/CVEs from pasted text (no engagement needed)."""
    return _as_json(await asyncio.to_thread(enrich.analyse, req.text[:200_000]))


@router.get("/engagement/{engagement_id}")
async def engagement_intel(engagement_id: str):
    _require_engagement(engagement_id)
    return _as_json(await asyncio.to_thread(enrich.scan_engagement, engagement_id))


@router.get("/engagement/{engagement_id}/csv", response_class=PlainTextResponse)
async def engagement_csv(engagement_id: str):
    _require_engagement(engagement_id)
    result = await asyncio.to_thread(enrich.scan_engagement, engagement_id)
    return PlainTextResponse(enrich.to_csv(result), media_type="text/csv")


@router.get("/engagement/{engagement_id}/stix")
async def engagement_stix(engagement_id: str):
    """STIX 2.1 bundle of the public indicators, importable into MISP/OpenCTI/SIEMs."""
    _require_engagement(engagement_id)
    result = await asyncio.to_thread(enrich.scan_engagement, engagement_id)
    return enrich.to_stix(result)


@router.get("/status")
async def status():
    cat = await asyncio.to_thread(kev.load)
    return {"source": cat.source, "entries": len(cat.entries), "complete": cat.complete,
            "fetched_at": cat.fetched_at, "description": cat.describe()}


@router.post("/refresh")
async def refresh():
    """Force a fresh KEV download (needs internet). Falls back to cache/seed on failure."""
    cat = await asyncio.to_thread(kev.load, True)
    return {"source": cat.source, "entries": len(cat.entries), "complete": cat.complete,
            "description": cat.describe()}
