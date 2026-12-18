"""
Context-window budgeting for chat prompts.

llama.cpp rejects a request when prompt tokens + max_tokens exceed n_ctx.
Fortis builds prompts from a persona, prior turns and retrieved chunks, and
a long first answer plus retrieved context can overflow the window on the
second message. These helpers keep the prompt inside the budget by dropping
the oldest history first, then trimming retrieved context.

Token counts are estimated conservatively (3 chars/token). Code, JSON and
config text tokenize denser than prose, so the usual 4 chars/token estimate
under-counts exactly the content Fortis handles.
"""
from typing import Dict, List

CHARS_PER_TOKEN = 3
GENERATION_RESERVE = 2048   # matches the default max_tokens in the engine
SAFETY_MARGIN = 256         # chat-template overhead and estimation error
MIN_CONTEXT_TOKENS = 400    # always keep a little retrieved context
TRUNCATION_NOTE = "\n\n[retrieved context truncated to fit the model window]"


def est_tokens(text: str) -> int:
    return (len(text or "") + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def prompt_budget(n_ctx: int, reserve: int = GENERATION_RESERVE) -> int:
    """Tokens available for the prompt itself."""
    return max(512, n_ctx - reserve - SAFETY_MARGIN)


def trim_history(history: List[Dict[str, str]], max_tokens: int) -> List[Dict[str, str]]:
    """Keep the most recent turns whose combined size fits max_tokens."""
    kept: List[Dict[str, str]] = []
    used = 0
    for entry in reversed(history or []):
        cost = est_tokens(str(entry.get("content", ""))) + 8
        if used + cost > max_tokens:
            break
        kept.append(entry)
        used += cost
    kept.reverse()
    # a conversation must not start with an assistant turn after trimming
    while kept and kept[0].get("role") == "assistant":
        kept.pop(0)
    return kept


def truncate_text(text: str, max_tokens: int) -> str:
    max_chars = max(0, max_tokens * CHARS_PER_TOKEN - len(TRUNCATION_NOTE))
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + TRUNCATION_NOTE


def fit_prompt(system: str, history: List[Dict[str, str]], context: str,
               question_block: str, n_ctx: int,
               reserve: int = GENERATION_RESERVE):
    """Return (history, context) trimmed so the full prompt fits n_ctx.

    question_block is the fixed text wrapped around the context (the client
    question and closing instruction); it is never trimmed.
    """
    budget = prompt_budget(n_ctx, reserve)
    fixed = est_tokens(system) + est_tokens(question_block) + 16
    room = max(MIN_CONTEXT_TOKENS * 2, budget - fixed)
    # history may use at most 40% of the room, but never starves the context
    history = trim_history(history, int(room * 0.4))
    hist_tokens = sum(est_tokens(str(h.get("content", ""))) + 8 for h in history)
    context_room = max(MIN_CONTEXT_TOKENS, room - hist_tokens)
    return history, truncate_text(context, context_room)
