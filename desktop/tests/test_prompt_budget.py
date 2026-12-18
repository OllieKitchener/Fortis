"""Regression: second chat message must fit the model's context window."""
from core.prompt_budget import (
    est_tokens, fit_prompt, prompt_budget, GENERATION_RESERVE,
)

N_CTX = 8192


def _total(system, history, context, question):
    return (est_tokens(system) + sum(est_tokens(h["content"]) + 8 for h in history)
            + est_tokens(context) + est_tokens(question))


def _scenario():
    system = "S" * 2400                                   # persona + role (~800 est. tokens)
    history = [
        {"role": "user", "content": "Review my firewall config"},
        {"role": "assistant", "content": "A" * 6000},     # long first answer
    ]
    context = "C" * 14000                                 # 6 doc chunks + 4 framework chunks
    question = "\n\n=== Client question ===\nWhat should I fix first?\n\nAnswer as the consultant."
    return system, history, context, question


def test_unbudgeted_second_message_overflows():
    system, history, context, question = _scenario()
    assert _total(system, history, context, question) + GENERATION_RESERVE > N_CTX


def test_budgeted_second_message_fits():
    system, history, context, question = _scenario()
    h, c = fit_prompt(system, history, context, question, N_CTX)
    assert _total(system, h, c, question) <= prompt_budget(N_CTX)
    assert c  # some retrieved context is always kept


def test_small_prompt_is_untouched():
    h, c = fit_prompt("sys", [{"role": "user", "content": "hi"}], "ctx", "q", N_CTX)
    assert h == [{"role": "user", "content": "hi"}] and c == "ctx"


def test_history_never_starts_with_assistant():
    history = [{"role": "user", "content": "u" * 9000}, {"role": "assistant", "content": "a" * 300}]
    h, _ = fit_prompt("sys", history, "ctx", "q", N_CTX)
    assert not h or h[0]["role"] == "user"
