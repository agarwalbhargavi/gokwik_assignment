import os
from math import isfinite


def get_llm_settings() -> tuple[str, float]:
    model = os.getenv("OPENAI_MODEL", "").strip()
    if not model:
        raise ValueError("OPENAI_MODEL is required.")

    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "8"))
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("LLM_TIMEOUT_SECONDS must be positive and finite.")
    return model, timeout
