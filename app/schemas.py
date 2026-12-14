from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, Field, StringConstraints


class Category(StrEnum):
    ORDER_STATUS = "ORDER_STATUS"
    CANCELLATION = "CANCELLATION"
    RETURN_REFUND = "RETURN_REFUND"
    ADDRESS_CHANGE = "ADDRESS_CHANGE"
    PAYMENT_ISSUE = "PAYMENT_ISSUE"
    PRODUCT_QUERY = "PRODUCT_QUERY"
    OTHER = "OTHER"


class ClassifyRequest(BaseModel):
    message: Annotated[
        str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2000)
    ]
    merchant_id: str | None = None


class LLMOutput(BaseModel):
    category: Category
    confidence: Annotated[float, Field(strict=True, ge=0, le=1)]
    order_id: str | None
    reason: Annotated[
        str, StringConstraints(min_length=1, max_length=200, pattern=r"\S")
    ] = Field(description="One short sentence explaining the classification.")


class ClassifyResponse(LLMOutput):
    needs_human: bool


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class ClassifyBatchRequest(BaseModel):
    items: Annotated[list[Any], Field(min_length=1, max_length=20)]


class ClassifyBatchResponse(BaseModel):
    results: list[ClassifyResponse | ErrorResponse]
