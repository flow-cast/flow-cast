from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from flow_cast.common.exceptions import DataValidationError, FlowCastError, UserNotFoundError


def register_error_handlers(app: FastAPI) -> None:
    def _handler(status: int):
        async def handle(_: Request, exc: FlowCastError) -> JSONResponse:
            return JSONResponse(status_code=status, content={"error": type(exc).__name__, "detail": str(exc)})
        return handle

    app.add_exception_handler(UserNotFoundError, _handler(404))
    app.add_exception_handler(DataValidationError, _handler(422))
    app.add_exception_handler(FlowCastError, _handler(500))
