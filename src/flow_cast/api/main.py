"""FastAPI entry point: uvicorn flow_cast.api.main:app"""
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from flow_cast.api.error_handlers import register_error_handlers
from flow_cast.api.routes import categorization, forecasting, insights, overview, risk, upload, users

API_PREFIX = "/api/v1"

app = FastAPI(title="FLOW_Cast API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("FLOW_CAST_CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)
register_error_handlers(app)

for module in (users, upload, categorization, insights, forecasting, risk, overview):
    app.include_router(module.router, prefix=API_PREFIX)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
