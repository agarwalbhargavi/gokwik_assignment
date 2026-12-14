import pytest
from fastapi.testclient import TestClient

from app.llm import SYSTEM_PROMPT
from app.main import app
from conftest import TEST_KEY

client = TestClient(app)


@pytest.mark.parametrize("failure", [
    "refusal", "api_error", "bad_json", "timeout",
    {"confidence": 1.5}, {"category": "UNKNOWN"}, {"reason": "   "}, {"reason": "x" * 201},
])
@pytest.mark.parametrize("recover", [True, False])
def test_retries_once(mock_openai, monkeypatch, failure, recover):
    replies, requests = mock_openai
    if failure == "timeout":
        monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0.25")
    replies.extend([failure, {} if recover else failure])
    message = "Mera AB123 order kahan hai?"

    response = client.post("/classify", json={"message": message})

    assert len(requests) == 2
    assert [request["input"][1:] for request in requests] == [
        [{"role": "user", "content": message}],
        [{"role": "user", "content": message}],
    ]
    if recover:
        assert response.status_code == 200
        assert response.json()["order_id"] == "AB123"
    else:
        if failure == "timeout":
            assert response.status_code == 504
            error = {"code": "LLM_TIMEOUT", "message": "Classification timed out."}
        else:
            assert response.status_code == 502
            error = {"code": "LLM_ERROR", "message": "Classification could not be completed."}
        assert response.json() == {"error": error}
        assert TEST_KEY not in response.text
        assert SYSTEM_PROMPT.splitlines()[0] not in response.text
        assert "traceback" not in response.text.lower()
