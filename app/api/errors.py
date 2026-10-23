import logging
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas.common import ApiError, ApiErrorResponse, ApiMetadata

logger = logging.getLogger(__name__)

ERRORS_BY_STATUS = {
    status.HTTP_400_BAD_REQUEST: ("invalid_request", "The request is invalid.", False),
    status.HTTP_401_UNAUTHORIZED: ("unauthorized", "Invalid internal API credentials.", False),
    status.HTTP_403_FORBIDDEN: ("forbidden", "The request is not allowed.", False),
    status.HTTP_404_NOT_FOUND: ("not_found", "The requested resource was not found.", False),
    status.HTTP_422_UNPROCESSABLE_CONTENT: (
        "validation_error",
        "The request payload is invalid.",
        False,
    ),
    status.HTTP_429_TOO_MANY_REQUESTS: (
        "rate_limited",
        "The request rate limit has been reached.",
        True,
    ),
    status.HTTP_502_BAD_GATEWAY: (
        "provider_unavailable",
        "The AI provider is temporarily unavailable.",
        True,
    ),
    status.HTTP_503_SERVICE_UNAVAILABLE: (
        "service_unavailable",
        "The AI service is temporarily unavailable.",
        True,
    ),
    status.HTTP_504_GATEWAY_TIMEOUT: (
        "provider_timeout",
        "The AI provider did not respond in time.",
        True,
    ),
}


def install_exception_handlers(application: FastAPI) -> None:
    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exception: RequestValidationError,
    ) -> JSONResponse:
        details = {
            "violations": [
                {
                    "location": [str(part) for part in error["loc"]],
                    "message": error["msg"],
                    "type": error["type"],
                }
                for error in exception.errors()
            ]
        }
        return build_error_response(
            request,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            details=details,
        )

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exception: HTTPException) -> JSONResponse:
        return build_error_response(
            request,
            status_code=exception.status_code,
            headers=exception.headers,
        )

    @application.exception_handler(Exception)
    async def unexpected_exception_handler(request: Request, exception: Exception) -> JSONResponse:
        logger.exception("Unhandled AI API exception", exc_info=exception)
        return build_error_response(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


def build_error_response(
    request: Request,
    status_code: int,
    details: dict[str, object] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    error_code, message, retryable = ERRORS_BY_STATUS.get(
        status_code,
        ("internal_error", "The AI service could not complete the request.", status_code >= 500),
    )
    payload = ApiErrorResponse(
        metadata=ApiMetadata(request_id=request_id_from_request(request)),
        error=ApiError(
            code=error_code,
            message=message,
            retryable=retryable,
            details=details,
        ),
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers=headers,
    )


def request_id_from_request(request: Request) -> UUID:
    supplied = request.headers.get("X-Request-ID", "")
    try:
        return UUID(supplied)
    except ValueError:
        return uuid4()
