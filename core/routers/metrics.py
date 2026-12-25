"""Latency metrics API (see core/metrics.py for the definitions)."""
from dataclasses import asdict
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from .. import metrics

router = APIRouter(prefix="/metrics", tags=["metrics"])


def _config() -> dict:
    try:
        from engine import llama_engine as le
        return le._config_snapshot()
    except Exception:
        return {}


@router.get("/latency")
async def latency(kind: Optional[str] = None, limit: int = 20, last: int = 200):
    """Summary per kind (count, errors, mean/p50/p95 latency, time to first token, tokens/s ...) plus the most
    recent calls. kind: chat | stream | json | report | triage."""
    limit = max(0, min(limit, 200))
    return {
        "summary": metrics.recorder.summary(kind, max(1, min(last, 1000))),
        "recent": [asdict(s) for s in metrics.recorder.recent(limit, kind)],
        "config": _config(),
    }


@router.get("/latency.csv", response_class=PlainTextResponse)
async def latency_csv():
    """Every recorded call as CSV, ready for a spreadsheet (compare CPU vs GPU, context sizes, models)."""
    return PlainTextResponse(metrics.recorder.to_csv(), media_type="text/csv")


@router.post("/reset")
async def reset():
    metrics.recorder.reset()
    return {"status": "cleared"}
