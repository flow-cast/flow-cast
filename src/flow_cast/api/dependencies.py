"""Shared FastAPI dependencies. The pipeline is built once and reused across requests."""
from functools import lru_cache

from flow_cast.pipeline.inference_pipeline import InferencePipeline
from flow_cast.pipeline.workflow_context import WorkflowContext


@lru_cache(maxsize=1)
def get_pipeline() -> InferencePipeline:
    return InferencePipeline()


@lru_cache(maxsize=64)
def get_context(user_id: str) -> WorkflowContext:
    return get_pipeline().run(user_id)
