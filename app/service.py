import re
from collections import OrderedDict

from app import llm
from app.schemas import Category, ClassifyRequest, ClassifyResponse, LLMOutput

_CACHE_LIMIT = 1000
_cache: OrderedDict[str, LLMOutput] = OrderedDict()


def _find_order_id(message: str, order_id: str | None) -> str | None:
    candidate = (order_id or "").strip().removeprefix("#")
    if not candidate:
        return None

    # Hyphens and underscores can be part of an order ID.
    match = re.search(rf"(?<![\w-]){re.escape(candidate)}(?![\w-])", message, re.IGNORECASE)
    return match.group() if match else None


async def classify(request: ClassifyRequest) -> ClassifyResponse:
    key = " ".join(request.message.split()).casefold()
    result = _cache.get(key)
    if result is None:
        result = await llm.classify_message(request.message)
        _cache[key] = result
    _cache.move_to_end(key)
    if len(_cache) > _CACHE_LIMIT:
        _cache.popitem(last=False)

    return ClassifyResponse(
        category=result.category,
        confidence=result.confidence,
        order_id=_find_order_id(request.message, result.order_id),
        needs_human=result.confidence < 0.6 or result.category == Category.OTHER,
        reason=result.reason,
    )
