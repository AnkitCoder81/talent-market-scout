"""LLM factory plus one helper that makes structured output reliable.

structured_call() = schema-bound model -> retry (3x, exponential backoff) ->
optional fallback model. Anything still failing raises, and callers decide on a
deterministic fallback (every node that uses it has one).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Type, TypeVar

from pydantic import BaseModel

from . import config as cfg

T = TypeVar("T", bound=BaseModel)


def _build(provider: str, model: str):
    from langchain.chat_models import init_chat_model
    return init_chat_model(model, model_provider=provider, temperature=0)


@lru_cache(maxsize=1)
def get_llm():
    if cfg.OFFLINE:
        from .testing import FakeScoutLLM
        return FakeScoutLLM()
    return _build(cfg.LLM_PROVIDER, cfg.LLM_MODEL)


@lru_cache(maxsize=1)
def get_fallback_llm():
    if cfg.OFFLINE or not cfg.FALLBACK_LLM_MODEL:
        return None
    return _build(cfg.FALLBACK_LLM_PROVIDER or cfg.LLM_PROVIDER, cfg.FALLBACK_LLM_MODEL)


def _bind_schema(llm, schema, provider: str):
    # Newer Claude models do not support forced tool-calling for structured output;
    # native JSON-schema mode is the supported path. OpenAI/Gemini defaults are fine.
    if cfg.STRUCTURED_METHOD:
        return llm.with_structured_output(schema, method=cfg.STRUCTURED_METHOD)
    if provider == "anthropic":
        return llm.with_structured_output(schema, method="json_schema")
    return llm.with_structured_output(schema)


def structured_call(schema: Type[T], messages: list) -> T:
    primary = _bind_schema(get_llm(), schema, cfg.LLM_PROVIDER).with_retry(
        stop_after_attempt=3, wait_exponential_jitter=not cfg.OFFLINE
    )
    fallbacks = []
    # Tool-calling structured output on some providers (notably Groq) sometimes returns HTTP 400
    # "tool_use_failed". Native JSON-schema mode is a different code path, so try it before giving up.
    if not cfg.STRUCTURED_METHOD and cfg.LLM_PROVIDER in ("groq", "openai"):
        fallbacks.append(get_llm().with_structured_output(schema, method="json_schema"))
    fb = get_fallback_llm()
    if fb:
        fallbacks.append(_bind_schema(fb, schema, cfg.FALLBACK_LLM_PROVIDER or cfg.LLM_PROVIDER))
    runnable = primary.with_fallbacks(fallbacks) if fallbacks else primary
    out = runnable.invoke(messages)
    if isinstance(out, dict):
        out = schema.model_validate(out)
    if not isinstance(out, schema):
        raise ValueError(f"model returned {type(out).__name__}, expected {schema.__name__}")
    return out
