from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from flow_cast.common.exceptions import (
    DataValidationError,
    FlowCastError,
    InsufficientHistoryError,
    InvalidRequestError,
    UserDataNotFoundError,
    UserNotFoundError,
)

STATUS_CODES = {
    InvalidRequestError: 400,
    UserNotFoundError: 404,
    UserDataNotFoundError: 404,
    DataValidationError: 422,
    InsufficientHistoryError: 422,
    FlowCastError: 500,   # includes missing model, schema mismatch and inference failures
}


def register_error_handlers(app: FastAPI) -> None:
    def _handler(status: int):
        async def handle(_: Request, exc: FlowCastError) -> JSONResponse:
            return JSONResponse(status_code=status,
                                content={"error": type(exc).__name__, "detail": str(exc)})
        return handle

    for exception, status in STATUS_CODES.items():
        app.add_exception_handler(exception, _handler(status))

    async def invalid_request(request: Request, exc: RequestValidationError):
        # The forecast endpoints report malformed requests as 400; others keep FastAPI's 422.
        if "/forecast" not in request.url.path:
            return await request_validation_exception_handler(request, exc)
        return JSONResponse(status_code=400, content=jsonable_encoder({
            "error": "InvalidRequestError",
            "detail": "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()),
        }))

    app.add_exception_handler(RequestValidationError, invalid_request)
