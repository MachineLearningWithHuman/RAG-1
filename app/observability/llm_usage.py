"""Token usage and cost of each LLM generation.

Tokens come from the model server when it reports them (Ollama returns
prompt_eval_count / eval_count, exposed by LangChain as usage_metadata),
labelled source="reported". Otherwise they are estimated from characters
(about 4 per token) and labelled source="estimated", never presented as
measured.

Cost: for a hosted model with known prices (LLM_PRICE_INPUT_USD_PER_MTOK,
LLM_PRICE_OUTPUT_USD_PER_MTOK),
    cost = input_tokens / 1e6 * input_price + output_tokens / 1e6 * output_price.
For a local model (Ollama) there is no per-token price: its cost comes
from GPU/CPU utilisation, electricity, hardware depreciation and
infrastructure overhead, so no cost is recorded here and prices for a
local provider are ignored.
"""

from app.core.config import settings
from app.observability.metrics import LLM_ESTIMATED_COST, LLM_TOKENS

LOCAL_PROVIDERS = {"ollama"}
CHARS_PER_TOKEN = 4


def _estimate(chars: int) -> int:
    return max(1, round(chars / CHARS_PER_TOKEN)) if chars else 0


def record_llm_usage(
    message,
    *,
    provider: str,
    model: str,
    prompt_chars: int,
    duration_ms: float,
) -> dict:
    """Record token (and, for hosted models, cost) metrics; return them."""

    usage = getattr(message, "usage_metadata", None) or {}
    text = message if isinstance(message, str) else getattr(message, "content", "") or ""
    if usage.get("input_tokens") is not None and usage.get("output_tokens") is not None:
        input_tokens, output_tokens = int(usage["input_tokens"]), int(usage["output_tokens"])
        source = "reported"
    else:
        input_tokens, output_tokens = _estimate(prompt_chars), _estimate(len(text))
        source = "estimated"

    LLM_TOKENS.labels(provider, model, "input", source).inc(input_tokens)
    LLM_TOKENS.labels(provider, model, "output", source).inc(output_tokens)

    cost = None
    input_price = settings.LLM_PRICE_INPUT_USD_PER_MTOK
    output_price = settings.LLM_PRICE_OUTPUT_USD_PER_MTOK
    if provider not in LOCAL_PROVIDERS and input_price is not None and output_price is not None:
        cost = input_tokens / 1e6 * input_price + output_tokens / 1e6 * output_price
        LLM_ESTIMATED_COST.labels(provider, model).inc(cost)

    return {
        "provider": provider,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "token_source": source,
        "duration_ms": round(duration_ms, 1),
        "estimated_cost_usd": None if cost is None else round(cost, 8),
    }
