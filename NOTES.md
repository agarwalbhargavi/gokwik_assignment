# Implementation notes

## AI log

- Phase 2 initially rejected model order IDs using a case-sensitive substring check inside the LLM wrapper. Phase 3 moved the check into the service, which matches whole tokens without regard to case and returns the spelling from the customer message or null.
- The Phase 3 API tests mocked the classifier function, so they could miss failures in SDK parsing and retries. Phase 4 moved the mock to the SDK's HTTP transport and verifies exactly two attempts on repeated failures.
- The first README paired a curl command with a response from a separate live test-client request. I ran the documented curl against Uvicorn and pasted its actual response.

## Trade-offs

- The take-home omits a database, authentication, and Docker to keep local setup small. The in-memory cache and batch concurrency limit work within a single process and batch, respectively.
- The request accepts `merchant_id` for API compatibility. Classification currently uses only the message, so there is no merchant-specific policy or taxonomy.

## Scale at 1 million calls per week

- Budget provider requests and tokens for peak traffic. Track rate-limit responses, retry volume, and cost per classification. Apply per-merchant and global limits to keep one merchant's burst from affecting everyone.
- Measure p50, p95, and p99 latency, including timeout and retry time. Use a bounded queue for bursts where callers can accept asynchronous completion, with backpressure when the queue fills.
- Use Redis for a shared cache with a TTL, model and prompt versions in the key, and merchant isolation where required. Use a keyed hash for normalized messages and recheck order IDs against each incoming message.
- Monitor cache hit rate, provider errors, latency, queue depth, and classification and human-review rates. Keep customer messages and credentials out of telemetry.

## Classification quality

- Build a labelled holdout set across merchants and channels. Include English, Hindi, and Hinglish, plus ambiguous and multi-intent messages.
- Track per-category precision and recall alongside the confusion matrix and order ID extraction accuracy. Evaluate each model or prompt change against the same holdout set.
- Review low-confidence cases and human corrections. Add representative misses to regression tests and use reviewed labels to assess the human-review threshold.
