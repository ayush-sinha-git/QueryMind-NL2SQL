"""Shared OpenRouter POST with bounded retry on transient throttling/outages."""

import asyncio
from typing import Any

import httpx

RETRY_STATUSES = {429, 502, 503, 504}
MAX_ATTEMPTS = 3
BASE_DELAY_SECONDS = 1.0
MAX_DELAY_SECONDS = 8.0


def _delay(response: httpx.Response, attempt: int) -> float:
    """Seconds to wait before a retry: the Retry-After header if given, else exponential backoff (capped)."""
    retry_after = response.headers.get("retry-after")
    try:
        if retry_after is not None:
            return min(float(retry_after), MAX_DELAY_SECONDS)
    except ValueError:
        pass
    return min(BASE_DELAY_SECONDS * 2**attempt, MAX_DELAY_SECONDS)


async def post_with_retry(
    client: httpx.AsyncClient, url: str, *, headers: dict[str, str], json: Any
) -> httpx.Response:
    """POST, retrying 429/5xx with backoff (honouring Retry-After). Returns the
    final response; callers still call raise_for_status()."""
    response = await client.post(url, headers=headers, json=json)
    for attempt in range(MAX_ATTEMPTS - 1):
        if response.status_code not in RETRY_STATUSES:
            break
        await asyncio.sleep(_delay(response, attempt))
        response = await client.post(url, headers=headers, json=json)
    return response
