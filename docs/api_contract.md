# API contract (`/api/v1`)

| Method & path | Returns |
|---|---|
| `GET /health` | `{status}` |
| `GET /users`, `GET /users/{user_id}` | user ids / profile |
| `POST /upload/transactions` | validates a CSV, stages it in `data/interim/`; returns rows, users, warnings |
| `GET /categorization/{user_id}` | summary totals + category spending |
| `GET /insights/{user_id}` | insight sentences, trend, recurring, anomalies |
| `GET /forecast/{user_id}` | 30-day daily `inflow, outflow, net_cashflow, projected_balance` + summary + `model_used` |
| `GET /risk/{user_id}` | status, score, reserve breach details, explanation, recommendations |
| `GET /overview/{user_id}` | dashboard bundle of the above |

Errors: `{"error": "<ExceptionName>", "detail": "..."}` — 404 unknown user, 422 invalid data, 500 other.
Interactive docs at `/docs` when the server runs (`make api`).
