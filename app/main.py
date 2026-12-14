import asyncio
import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException

from app import service
from app.llm import LLMBadResponseError, LLMTimeoutError
from app.schemas import (
    ClassifyBatchRequest,
    ClassifyBatchResponse,
    ClassifyRequest,
    ClassifyResponse,
    ErrorDetail,
    ErrorResponse,
)

app = FastAPI()
logger = logging.getLogger("uvicorn.error.classifier")
INDEX_FILE = Path(__file__).resolve().parent.parent / "static" / "index.html"

INVALID_INPUT_MESSAGE = "Request body does not match the expected format."
HTTP_ERRORS = {
    404: ("NOT_FOUND", "The requested route was not found."),
    405: ("METHOD_NOT_ALLOWED", "This method is not allowed for the requested route."),
    422: ("INVALID_INPUT", INVALID_INPUT_MESSAGE),
    500: ("INTERNAL_ERROR", "An unexpected error occurred."),
    502: ("LLM_ERROR", "Classification could not be completed."),
    504: ("LLM_TIMEOUT", "Classification timed out."),
}


def error_body(code: str, message: str) -> ErrorResponse:
    return ErrorResponse(error=ErrorDetail(code=code, message=message))


def error_response(status_code, code, message, headers=None):
    body = error_body(code, message)
    return JSONResponse(body.model_dump(), status_code=status_code, headers=headers)


@app.middleware("http")
async def handle_unexpected_error(request: Request, call_next):
    request_id = uuid4().hex
    started = perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        response = error_response(500, *HTTP_ERRORS[500])
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s elapsed_ms=%.2f category=%s status=%s",
        request_id,
        (perf_counter() - started) * 1000,
        getattr(request.state, "category", "-"),
        response.status_code,
    )
    return response


@app.exception_handler(RequestValidationError)
async def handle_invalid_input(request: Request, exc: RequestValidationError):
    return error_response(422, "INVALID_INPUT", INVALID_INPUT_MESSAGE)


@app.exception_handler(HTTPException)
async def handle_http_error(request: Request, exc: HTTPException):
    if exc.status_code == 400 and exc.detail == "There was an error parsing the body":
        return error_response(422, "INVALID_INPUT", INVALID_INPUT_MESSAGE)
    code, message = HTTP_ERRORS.get(exc.status_code, ("HTTP_ERROR", "The request failed."))
    return error_response(exc.status_code, code, message, headers=exc.headers)


@app.get("/", response_class=FileResponse, include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(INDEX_FILE, media_type="text/html")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def classify_item(payload: ClassifyRequest) -> ClassifyResponse:
    try:
        return await service.classify(payload)
    except LLMBadResponseError:
        raise HTTPException(status_code=502) from None
    except LLMTimeoutError:
        raise HTTPException(status_code=504) from None


@app.post(
    "/classify",
    response_model=ClassifyResponse,
    responses={status: {"model": ErrorResponse} for status in (422, 500, 502, 504)},
)
async def classify(payload: ClassifyRequest, request: Request) -> ClassifyResponse:
    result = await classify_item(payload)
    request.state.category = result.category.value
    return result


@app.post(
    "/classify/batch",
    response_model=ClassifyBatchResponse,
    responses={status: {"model": ErrorResponse} for status in (422, 500)},
)
async def classify_batch(payload: ClassifyBatchRequest, request: Request) -> ClassifyBatchResponse:
    slots = asyncio.Semaphore(5)

    async def process(item: object) -> ClassifyResponse | ErrorResponse:
        try:
            validated = ClassifyRequest.model_validate(item)
        except ValidationError:
            return error_body(*HTTP_ERRORS[422])
        async with slots:
            try:
                return await classify_item(validated)
            except HTTPException as exc:
                return error_body(*HTTP_ERRORS[exc.status_code])
            except Exception:
                return error_body(*HTTP_ERRORS[500])

    results = await asyncio.gather(*(process(item) for item in payload.items))
    categories = {result.category.value for result in results if isinstance(result, ClassifyResponse)}
    request.state.category = ",".join(sorted(categories)) or "-"
    return ClassifyBatchResponse(results=results)
