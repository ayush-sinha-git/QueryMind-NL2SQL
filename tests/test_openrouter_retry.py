import asyncio

import httpx

from querymind_gateway import openrouter


def run(handler):
    async def go():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await openrouter.post_with_retry(client, "https://x.test", headers={}, json={})

    return asyncio.run(go())


def test_retries_429_then_succeeds(monkeypatch) -> None:
    monkeypatch.setattr(openrouter, "BASE_DELAY_SECONDS", 0)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429 if len(calls) < 3 else 200, json={"ok": True})

    assert run(handler).status_code == 200
    assert len(calls) == 3


def test_gives_up_after_max_attempts(monkeypatch) -> None:
    monkeypatch.setattr(openrouter, "BASE_DELAY_SECONDS", 0)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, headers={"retry-after": "0"})

    assert run(handler).status_code == 429
    assert len(calls) == openrouter.MAX_ATTEMPTS


def test_does_not_retry_client_errors() -> None:
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401)

    assert run(handler).status_code == 401
    assert len(calls) == 1
