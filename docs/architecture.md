# Architecture

Layers, top to bottom: **Frontend → API → Pipeline → Financial stages → Data/Features/Preprocessing.**

| Layer | Package | Responsibility |
|---|---|---|
| API | `flow_cast.api` | HTTP only: parse request, call the pipeline, shape the JSON. No financial or ML logic. |
| Pipeline | `flow_cast.pipeline` | Orchestrates the four stages and shares state via `WorkflowContext`. |
| Stages | `flow_cast.stages.stage_{1..4}_*` | One stage = one question (see `workflow.md`). Each has a `service.py` entry point. |
| Models | `flow_cast.models` | Save/load trained artifacts and metadata. |
| Data layer | `flow_cast.data`, `preprocessing`, `features` | Load, validate, clean, split, engineer features. |
| Common | `flow_cast.common` | Paths, config loading, exceptions, logging. |

## Why the separation
- A route that trains or scores models cannot be reused by the CLI scripts or tested without HTTP. Routes call
  `get_context(user_id)`, which runs `InferencePipeline` — the same code path as `scripts/run_pipeline.py`.
- Every tunable number lives in `configs/*.yaml`; risk thresholds in particular are never in code.
- Dependency direction is one-way: stages import data/features/common; nothing imports the API.
  (Stage 2 consumes Stage 1's result; Stage 4 consumes Stage 3's projected balance.)
