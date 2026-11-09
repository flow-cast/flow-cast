import io

import pandas as pd
from fastapi import APIRouter, File, UploadFile

from flow_cast.common.exceptions import DataValidationError
from flow_cast.common.paths import load_config, project_path
from flow_cast.data.validator import validate_dataset

router = APIRouter(prefix="/upload", tags=["upload"])


@router.post("/transactions")
async def upload_transactions(file: UploadFile = File(...)) -> dict:
    """Validate an uploaded transactions CSV and stage it under data/interim/ (raw data is untouched)."""
    try:
        df = pd.read_csv(io.BytesIO(await file.read()), parse_dates=["transaction_date"])
    except Exception as exc:
        raise DataValidationError(f"Could not read CSV: {exc}") from exc
    warnings = validate_dataset(df, "transactions")
    out_dir = project_path(load_config("data_config")["paths"]["interim_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "uploaded_transactions.csv", index=False)
    return {"rows": len(df), "users": sorted(df["user_id"].unique().tolist()), "warnings": warnings}
