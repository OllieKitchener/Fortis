"""SOC triage agent API."""
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import store
from ..agent import triage as agent

router = APIRouter(prefix="/agent", tags=["agent"])


class TriageRequest(BaseModel):
    text: str
    engagement_id: Optional[str] = None
    use_llm: Optional[bool] = None       # None = server default (FORTIS_AGENT_LLM)
    markdown: bool = False


class QueueRequest(TriageRequest):
    llm_top_n: int = 3


def _check(req: TriageRequest) -> None:
    if not req.text.strip():
        raise HTTPException(400, "Provide the alert text to triage.")
    if len(req.text) > 200_000:
        raise HTTPException(413, "Alert text is too large (200,000 characters max).")
    if req.engagement_id and not store.get_engagement(req.engagement_id):
        raise HTTPException(404, f"Engagement '{store.clean(req.engagement_id)}' not found.")


@router.post("/triage")
async def triage_one(req: TriageRequest):
    _check(req)
    result = await agent.triage(req.text, req.engagement_id, req.use_llm)
    return {"markdown": agent.to_markdown(result)} if req.markdown else result.to_dict()


@router.post("/queue")
async def triage_many(req: QueueRequest):
    _check(req)
    results = await agent.triage_queue(req.text, req.engagement_id, max(0, min(req.llm_top_n, 10)), req.use_llm)
    if req.markdown:
        return {"markdown": agent.queue_to_markdown(results)}
    return {"count": len(results), "alerts": [r.to_dict() for r in results]}
