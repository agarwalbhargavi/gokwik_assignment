import asyncio
import logging
import re

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import service
from app.main import app, handle_unexpected_error

client = TestClient(app)


def test_health_does_not_call_llm(mock_openai):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert mock_openai[1] == []


def test_request_log_omits_message(mock_openai, caplog):
    mock_openai[0].append({})
    message = "Private customer message AB123"

    with caplog.at_level(logging.INFO):
        response = client.post("/classify", json={"message": message})

    assert response.status_code == 200
    request_id = response.headers["X-Request-ID"]
    assert re.search(
        rf"request_id={request_id} elapsed_ms=\d+\.\d{{2}} category=ORDER_STATUS status=200",
        caplog.text,
    )
    assert message not in caplog.text


@pytest.mark.parametrize("body", [{}, {"message": 12}, {"message": "  "}, {"message": "x" * 2001}])
def test_invalid_input(body, mock_openai):
    response = client.post("/classify", json=body)
    assert response.status_code == 422
    assert response.json() == {"error": {
        "code": "INVALID_INPUT",
        "message": "Request body does not match the expected format.",
    }}
    assert mock_openai[1] == []


@pytest.mark.parametrize("content", [b"{", b'{"message":"\xff"}'])
def test_malformed_json(content):
    response = client.post("/classify", content=content, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_INPUT"


def test_trims_before_checking_length(mock_openai):
    replies, requests = mock_openai
    replies.append({})
    message = "x" * 2000
    response = client.post("/classify", json={"message": f"  {message}  "})
    assert response.status_code == 200
    assert requests[0]["input"][1:] == [{"role": "user", "content": message}]


def test_cache_normalizes_messages_and_rechecks_order_id(mock_openai):
    replies, requests = mock_openai
    replies.append({})

    first = client.post("/classify", json={"message": "Where is #AB123?"})
    second = client.post("/classify", json={"message": "  where  IS #ab123?  "})

    assert first.status_code == second.status_code == 200
    assert first.json()["order_id"] == "AB123"
    assert second.json()["order_id"] == "ab123"
    assert len(requests) == 1


def test_cache_evicts_least_recently_used_entry(mock_openai, monkeypatch):
    replies, requests = mock_openai
    replies.extend([{}, {}, {}, {}])
    monkeypatch.setattr(service, "_CACHE_LIMIT", 2)

    for message in ("First", "Second", "FIRST", "Third", "First", "Second"):
        assert client.post("/classify", json={"message": message}).status_code == 200

    assert [request["input"][1]["content"] for request in requests] == [
        "First", "Second", "Third", "Second",
    ]


def test_cache_only_stores_validated_results(mock_openai):
    replies, requests = mock_openai
    replies.extend([{"confidence": 1.5}, {"confidence": 1.5}, {}])
    payload = {"message": "Where is AB123?"}

    assert client.post("/classify", json=payload).status_code == 502
    assert client.post("/classify", json=payload).status_code == 200
    assert client.post("/classify", json=payload).status_code == 200
    assert len(requests) == 3


@pytest.mark.parametrize(
    ("method", "path", "kwargs", "status", "code"),
    [
        ("GET", "/missing", {}, 404, "NOT_FOUND"),
        ("GET", "/classify", {}, 405, "METHOD_NOT_ALLOWED"),
    ],
)
def test_http_errors(method, path, kwargs, status, code):
    response = client.request(method, path, **kwargs)
    assert response.status_code == status
    assert set(response.json()) == {"error"}
    assert set(response.json()["error"]) == {"code", "message"}
    assert response.json()["error"]["code"] == code
    if status == 405:
        assert response.headers["allow"] == "POST"


@pytest.mark.parametrize(
    ("category", "confidence", "message", "model_id", "order_id", "needs_human"),
    [
        ("ORDER_STATUS", 0.6, "Mera #Ab-123 order kahan hai?", "ab-123", "Ab-123", False),
        ("ORDER_STATUS", 0.59, "Order aB123?", "#AB123", "aB123", True),
        ("OTHER", 0.99, "Hello", None, None, True),
        ("ORDER_STATUS", 0.9, "Order #XAB123?", "AB123", None, False),
        ("ORDER_STATUS", 0.9, "Order #AB1234?", "AB123", None, False),
        ("ORDER_STATUS", 0.9, "Order #AB123-4?", "AB123", None, False),
        ("ORDER_STATUS", 0.9, "Where is my order?", "invented", None, False),
        ("ORDER_STATUS", 0.9, "Order AB.123?", "AB.123", "AB.123", False),
    ],
)
def test_classify(mock_openai, category, confidence, message, model_id, order_id, needs_human):
    replies, requests = mock_openai
    reason = "The customer is asking for help."
    replies.append({"category": category, "confidence": confidence, "order_id": model_id, "reason": reason})

    response = client.post("/classify", json={"message": f"  {message}  ", "merchant_id": "m1"})

    assert response.status_code == 200
    assert response.json() == {
        "category": category,
        "confidence": confidence,
        "order_id": order_id,
        "needs_human": needs_human,
        "reason": reason,
    }
    assert len(requests) == 1
    assert requests[0]["input"][1:] == [{"role": "user", "content": message}]


def test_unexpected_error_is_generic():
    test_app = FastAPI()
    test_app.middleware("http")(handle_unexpected_error)

    @test_app.get("/")
    async def fail():
        raise RuntimeError("sensitive exception details")

    response = TestClient(test_app).get("/")
    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "INTERNAL_ERROR", "message": "An unexpected error occurred."}
    }


@pytest.mark.parametrize("items", [[], [{"message": "hi"}] * 21])
def test_batch_rejects_invalid_size(items, mock_openai):
    response = client.post("/classify/batch", json={"items": items})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_INPUT"
    assert mock_openai[1] == []


def test_batch_returns_results_and_errors_in_order(mock_openai):
    replies, requests = mock_openai
    replies.extend([{}, "api_error", "api_error"])
    response = client.post("/classify/batch", json={"items": [
        {"message": 4}, {"message": "Where is #AB123?"}, {"message": "Please cancel"}, None,
    ]})

    assert response.status_code == 200
    first, second, third, fourth = response.json()["results"]
    assert first["error"]["code"] == fourth["error"]["code"] == "INVALID_INPUT"
    assert second["category"] == "ORDER_STATUS"
    assert second["order_id"] == "AB123"
    assert third["error"]["code"] == "LLM_ERROR"
    assert len(requests) == 3


def test_batch_caps_concurrency_and_preserves_input_order(mock_openai):
    active = 0
    peak = 0

    async def respond(message):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05 if message.endswith("0") else 0.01)
        active -= 1
        return {"reason": message}

    messages = [f"Customer message {i}" for i in range(20)]
    mock_openai[0].extend([respond] * len(messages))
    response = client.post("/classify/batch", json={"items": [{"message": m} for m in messages]})

    assert response.status_code == 200
    assert peak == 5
    assert [result["reason"] for result in response.json()["results"]] == messages
