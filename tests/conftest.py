import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from app import llm, service

TEST_KEY = "test-key-never-sent-to-openai"
DEFAULT_OUTPUT = {
    "category": "ORDER_STATUS",
    "confidence": 0.9,
    "order_id": "AB123",
    "reason": "The customer asks where their order is.",
}


@pytest.fixture(autouse=True)
def mock_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", TEST_KEY)
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "8")
    requests = []
    replies = []

    async def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        assert body["model"] == "test-model"
        schema = body["text"]["format"]["schema"]
        assert set(schema["properties"]) == set(DEFAULT_OUTPUT)
        assert replies, "Unexpected provider call"
        reply = replies.pop(0)
        if callable(reply):
            reply = await reply(body["input"][1]["content"])

        if reply == "timeout":
            await asyncio.sleep(5)
        if reply == "api_error":
            return httpx.Response(503, json={
                "type": "error",
                "error": {"type": "overloaded_error", "message": f"{TEST_KEY} {llm.SYSTEM_PROMPT}"},
            })

        output = DEFAULT_OUTPUT | (reply if isinstance(reply, dict) else {})
        content = {"type": "refusal", "refusal": "Declined"} if reply == "refusal" else {
            "type": "output_text",
            "text": "{" if reply == "bad_json" else json.dumps(output),
            "annotations": [],
        }
        return httpx.Response(200, json={
            "status": "completed",
            "output": [{
                "id": "msg_test",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [content],
            }],
        })

    def build_client(**kwargs):
        return AsyncOpenAI(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
            **kwargs,
        )

    llm._get_client.cache_clear()
    service._cache.clear()
    monkeypatch.setattr(llm, "AsyncOpenAI", build_client)
    yield replies, requests
    if llm._get_client.cache_info().currsize:
        asyncio.run(llm._get_client().close())
    llm._get_client.cache_clear()
    service._cache.clear()
