# D2C message classifier

A FastAPI service that classifies customer messages in English, Hindi, and Hinglish using OpenAI Structured Outputs. It supports single and batch requests.

## Install and run

1. From the project root, create and activate a virtual environment with Python 3.11 or newer.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the dependencies.

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Create your local settings file with `test -f .env || cp .env.example .env`. Set `OPENAI_API_KEY` and choose an `OPENAI_MODEL` that your API project can access and that supports Structured Outputs. The live example below used `gpt-5.6-luna`. `LLM_TIMEOUT_SECONDS` defaults to 8 seconds per attempt. Keep the real key in the Git-ignored `.env` file.

4. Load the settings and start the server.

   ```bash
   set -a
   source ./.env
   set +a
   uvicorn app.main:app --reload
   ```

## Browser frontend

With the server running, open [the classifier](http://127.0.0.1:8000/). Choose **Single message** to classify one message, or **Batch messages** and enter 1–20 messages, one per line. The optional merchant ID applies to every message in batch mode. Click **Classify** to see the results or errors in input order.

## Try the API

Run this from a second terminal.

```bash
curl -sS http://127.0.0.1:8000/classify \
  -H 'Content-Type: application/json' \
  --data '{"message":"Where is my order #GK98213? It has been a week"}'
```

Actual response from the curl command above. Confidence and wording may vary.

```json
{
  "category": "ORDER_STATUS",
  "confidence": 0.99,
  "order_id": "GK98213",
  "reason": "The customer is asking about a delivery delay and the current location of order GK98213.",
  "needs_human": false
}
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to explore the API. `GET /health` returns `{"status":"ok"}` without calling OpenAI. `POST /classify/batch` accepts an `items` array of 1–20 classification requests and returns ordered results or per-item errors. With the server running, `.venv/bin/python scripts/samples.py` sends all seven sample messages.

## Tests

From the project root with the virtual environment activated, run `pytest`. The suite uses a mocked OpenAI HTTP transport and runs without API credentials or a running server.
# gokwik_assignment
