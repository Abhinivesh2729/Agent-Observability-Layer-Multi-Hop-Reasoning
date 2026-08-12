"""Thin REST wrapper around the Sarvam AI Chat Completions API.

Endpoint and fields verified directly against the current official docs
(https://docs.sarvam.ai/api-reference/chat/chat-completions):

    POST {SARVAM_BASE_URL}/v1/chat/completions
    header: api-subscription-key: <SARVAM_API_KEY>
    body:   {model, messages, temperature, max_tokens}
    resp:   {choices:[{message:{content}, finish_reason}], usage:{prompt_tokens,
             completion_tokens, total_tokens}}

Raw REST (not the `sarvamai` SDK) so call-level timing and error handling stay
fully under this app's control for observability purposes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from backend.config import settings


class SarvamAPIError(Exception):
    """Normalizes all Sarvam call failures (HTTP, network, timeout, malformed
    response) into a single exception type so callers only handle one case."""


@dataclass
class SarvamUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class SarvamResult:
    content: str
    usage: SarvamUsage
    finish_reason: str
    model: str
    raw: dict[str, Any]


def chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 600,
    reasoning_effort: str | None = None,
    timeout: float = 30.0,
) -> SarvamResult:
    """Calls the Sarvam Chat Completions API and returns real usage/content.

    sarvam-105b is a reasoning model: by default it spends completion tokens
    on internal chain-of-thought (returned as `reasoning_content`) before
    writing the visible `content`, which can silently exhaust `max_tokens`
    with no answer produced. Per the Sarvam docs, `reasoning_effort` is
    explicitly disabled by passing JSON `null` (not by omitting the field,
    which defaults to "medium") — this app defaults to that, since exposing
    `reasoning_content` in the UI would violate the "no chain-of-thought"
    requirement, and disabling it also makes latency/cost/tokens predictable
    for the demo.

    Raises SarvamAPIError on any failure. Never retries internally — retries
    are the caller's responsibility so each attempt becomes its own traceable
    Observation.
    """
    url = f"{settings.sarvam_base_url}/v1/chat/completions"
    headers = {
        "api-subscription-key": settings.sarvam_api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "model": model or settings.sarvam_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }

    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as exc:
        body_preview = exc.response.text[:300]
        raise SarvamAPIError(
            f"Sarvam API returned {exc.response.status_code}: {body_preview}"
        ) from exc
    except httpx.TimeoutException as exc:
        raise SarvamAPIError(f"Sarvam API timed out after {timeout}s") from exc
    except httpx.RequestError as exc:
        raise SarvamAPIError(f"Sarvam API network error: {exc}") from exc

    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
        finish_reason = choice.get("finish_reason", "unknown")
        usage_raw = data["usage"]
        usage = SarvamUsage(
            prompt_tokens=usage_raw["prompt_tokens"],
            completion_tokens=usage_raw["completion_tokens"],
            total_tokens=usage_raw["total_tokens"],
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise SarvamAPIError(f"Malformed Sarvam response: missing {exc}") from exc

    if not content:
        raise SarvamAPIError(
            f"Sarvam returned no content (finish_reason={finish_reason!r}); "
            "the reasoning budget likely exhausted max_tokens before an answer "
            "was written — retry with more max_tokens"
        )

    return SarvamResult(
        content=content,
        usage=usage,
        finish_reason=finish_reason,
        model=data.get("model", payload["model"]),
        raw=data,
    )
