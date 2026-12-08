"""Turn an uploaded transactions CSV (bank export or FLOW_Cast format) into the training schema.

Only three things are required: a date, an amount and a description. Everything else is
taken from the file when present and derived otherwise; every derivation is reported in
`UploadReport` so the user can see what the model was actually given.
Format guide: docs/upload_format.md
"""
import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from flow_cast.common.exceptions import DataValidationError
from flow_cast.common.paths import load_config
from flow_cast.stages.stage_1_categorization.category_resolver import (
    category_from_rules,
    transaction_text,
)

FLOW_TYPES = ["expense", "income", "refund", "transfer_in", "transfer_out"]
INFLOW_TYPES = {"income", "refund", "transfer_in"}
TYPE_CATEGORY = {"income": "Income", "refund": "Refund",
                 "transfer_in": "Transfer", "transfer_out": "Transfer"}


@dataclass
class UploadReport:
    filename: str | None = None
    rows_received: int = 0
    rows_used: int = 0
    rows_dropped: dict = field(default_factory=dict)   # reason -> count
    columns_mapped: dict = field(default_factory=dict)  # schema column -> file column
    user_id: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    history_days: int = 0
    inferred: list[str] = field(default_factory=list)  # what was derived, not read
    warnings: list[str] = field(default_factory=list)

    def drop(self, reason: str, n: int) -> None:
        if n:
            self.rows_dropped[reason] = self.rows_dropped.get(reason, 0) + int(n)


def _cfg() -> dict:
    return load_config("data_config")["upload"]


def read_csv_bytes(content: bytes, filename: str | None = None) -> pd.DataFrame:
    cfg = _cfg()
    if not content:
        raise DataValidationError("The uploaded file is empty")
    if len(content) > cfg["max_file_mb"] * 1024 * 1024:
        raise DataValidationError(f"File is larger than {cfg['max_file_mb']} MB")
    try:
        df = pd.read_csv(io.BytesIO(content), dtype=str, skipinitialspace=True,
                         encoding="utf-8-sig")
    except Exception as exc:
        raise DataValidationError(f"Could not read '{filename or 'file'}' as CSV: {exc}") from exc
    if df.empty:
        raise DataValidationError("The CSV has a header but no rows")
    return df


def _norm_header(name: str) -> str:
    return re.sub(r"[\s\-/]+", "_", str(name).strip().lower())


def map_columns(df: pd.DataFrame, report: UploadReport) -> pd.DataFrame:
    """Rename recognised headers to schema names; unknown columns are kept untouched."""
    cfg = _cfg()
    headers = {_norm_header(c): c for c in df.columns}
    rename = {}
    for target, aliases in cfg["column_aliases"].items():
        if target in headers:            # exact schema name wins over any alias
            rename[headers[target]] = target
            continue
        for alias in aliases:
            if alias in headers and headers[alias] not in rename:
                rename[headers[alias]] = target
                break
    for col, target in rename.items():
        if target != col:
            report.columns_mapped[target] = col
    out = df.rename(columns=rename)
    for name, original in headers.items():   # schema-named columns in other case/spacing
        if name in ("user_id", "transaction_id", "account_id", "status",
                    "transaction_timestamp") and original not in rename:
            out = out.rename(columns={original: name})
    return out


def parse_amount(values: pd.Series) -> pd.Series:
    """'$1,234.50' -> 1234.5, '(45.00)' -> -45.0, '45.00-' -> -45.0; unreadable -> NaN."""
    s = values.astype(str).str.strip()
    negative = s.str.match(r"^\(.*\)$") | s.str.endswith("-")
    s = s.str.replace(r"[,$£€\s()]|USD|CR|DR", "", regex=True).str.rstrip("-")
    num = pd.to_numeric(s, errors="coerce")
    return num.where(~negative, -num.abs())


def _amounts(df: pd.DataFrame, report: UploadReport) -> pd.Series:
    if "amount" in df.columns:
        return parse_amount(df["amount"])
    if "debit" in df.columns or "credit" in df.columns:
        debit = parse_amount(df["debit"]).abs() if "debit" in df.columns else 0.0
        credit = parse_amount(df["credit"]).abs() if "credit" in df.columns else 0.0
        debit = debit.fillna(0.0) if isinstance(debit, pd.Series) else debit
        credit = credit.fillna(0.0) if isinstance(credit, pd.Series) else credit
        report.inferred.append("amount = credit - debit (separate debit/credit columns)")
        amount = credit - debit
        both_empty = np.ones(len(df), dtype=bool)
        for col in ("debit", "credit"):
            if col in df.columns:
                both_empty &= df[col].isna().to_numpy()
        return amount.where(~both_empty)
    raise DataValidationError(
        "No amount column. Provide 'amount' (negative = money out) or 'debit'/'credit' columns")


def _types(df: pd.DataFrame, signed: pd.Series, text: pd.Series, report: UploadReport) -> pd.Series:
    """Map given types to the training types, or infer them from the amount sign."""
    cfg = _cfg()
    if "transaction_type" in df.columns:
        lookup = {alias: t for t, aliases in cfg["type_aliases"].items() for alias in aliases}
        raw = df["transaction_type"].astype(str).str.strip().str.lower().str.replace(" ", "_")
        mapped = raw.map(lookup)
        unknown = sorted(raw[mapped.isna()].unique())
        if unknown:
            raise DataValidationError(
                f"Unknown transaction_type values {unknown[:10]}; allowed: {FLOW_TYPES} "
                "(common bank words such as debit/credit are also accepted)")
        return mapped
    if (signed >= 0).all():
        raise DataValidationError(
            "All amounts are positive and there is no transaction_type column, so money in "
            "and money out cannot be told apart. Make spending negative or add transaction_type")
    is_transfer = text.str.contains(r"\btransfer\b|\bxfer\b", regex=True)
    is_refund = text.str.contains(r"refund|reversal|return", regex=True)
    types = pd.Series(np.where(signed < 0, "expense", "income"), index=df.index)
    types[(signed > 0) & is_refund] = "refund"
    types[(signed > 0) & is_transfer] = "transfer_in"
    types[(signed < 0) & is_transfer] = "transfer_out"
    report.inferred.append("transaction_type from the amount sign (negative = expense; "
                           "'refund' / 'transfer' in the description are recognised)")
    return types


def _choose_user(df: pd.DataFrame, user_id: str | None, report: UploadReport) -> pd.DataFrame:
    if "user_id" not in df.columns or df["user_id"].isna().all():
        df = df.assign(user_id=user_id or _cfg()["default_user_id"])
        report.inferred.append(f"user_id set to '{df['user_id'].iloc[0]}'")
        return df
    df = df.assign(user_id=df["user_id"].astype(str).str.strip())
    users = sorted(df["user_id"].unique())
    if user_id is not None:
        if user_id not in users:
            raise DataValidationError(f"user_id '{user_id}' is not in the file; found {users[:20]}")
        report.drop("other users in the file", int((df["user_id"] != user_id).sum()))
        return df[df["user_id"] == user_id]
    if len(users) > 1:
        raise DataValidationError(
            f"The file holds {len(users)} users {users[:20]}; pass user_id to choose one")
    return df


def _accounts(df: pd.DataFrame, report: UploadReport) -> pd.DataFrame:
    """The forecast is for the checking account (account_id ending in the checking suffix)."""
    suffix = load_config("data_config")["validation"]["checking_account_suffix"]
    if "account_id" not in df.columns or df["account_id"].isna().all():
        report.inferred.append("all rows treated as one checking account")
        return df.assign(account_id=_cfg()["default_account_id"])
    acct = df["account_id"].astype(str).str.strip()
    if acct.str.endswith(suffix).any():
        report.drop("non-checking accounts (account_id not ending in "
                    f"'{suffix}')", int((~acct.str.endswith(suffix)).sum()))
        return df.assign(account_id=acct)[acct.str.endswith(suffix)]
    if acct.nunique() > 1:
        raise DataValidationError(
            f"{acct.nunique()} accounts and none ends in '{suffix}'. Upload one checking account "
            f"or mark it with an account_id ending in '{suffix}'")
    report.inferred.append(f"account '{acct.iloc[0]}' treated as the checking account")
    return df.assign(account_id=acct + "-" + suffix)


def _status(df: pd.DataFrame, report: UploadReport) -> pd.DataFrame:
    if "status" not in df.columns:
        return df.assign(status="completed")
    status = df["status"].astype(str).str.strip().str.lower()
    done = status.isin(_cfg()["completed_status"]) | df["status"].isna()
    report.drop("not completed (e.g. pending)", int((~done).sum()))
    return df[done].assign(status="completed")


def _file_is_newest_first(dates: pd.Series) -> bool:
    diffs = dates.diff().dropna()
    return (diffs < pd.Timedelta(0)).sum() > (diffs > pd.Timedelta(0)).sum()


def _balances(df: pd.DataFrame, current_balance: float | None, report: UploadReport) -> pd.Series:
    """balance_after_transaction for every row (rows must already be in chronological order)."""
    sign = np.where(df["transaction_type"].isin(INFLOW_TYPES), 1.0, -1.0)
    flows = pd.Series(sign * df["amount"].to_numpy(), index=df.index)
    given = parse_amount(df["balance_after_transaction"]) if "balance_after_transaction" in df else None

    if current_balance is not None:
        if given is not None and given.notna().iloc[-1] and abs(given.iloc[-1] - current_balance) > 1:
            report.warnings.append(
                f"current_balance {current_balance:,.2f} differs from the file's last balance "
                f"{given.iloc[-1]:,.2f}; current_balance was used")
        report.inferred.append("balances rebuilt backwards from current_balance")
        # balance after row i = current balance - every flow after row i
        return current_balance - flows[::-1].cumsum()[::-1].shift(-1, fill_value=0.0)
    if given is None:
        raise DataValidationError(
            "No balance information: add a 'balance' column (balance after each transaction) "
            "or pass current_balance (today's checking balance)")
    if given.isna().all():
        raise DataValidationError("The balance column has no readable numbers")
    if given.isna().any():
        report.warnings.append(f"{int(given.isna().sum())} missing balances filled from the "
                               "amounts and the nearest known balance")
        first = given.first_valid_index()
        start = given[first] - flows.loc[:first].sum()   # balance before the first row
        rebuilt = start + flows.cumsum()
        given = given.fillna(rebuilt)
    return given


def standardize_transactions(
    raw: pd.DataFrame, *, user_id: str | None = None, current_balance: float | None = None,
    filename: str | None = None,
) -> tuple[pd.DataFrame, UploadReport]:
    """Uploaded rows -> transactions in the training schema (ready for preprocess_datasets)."""
    cfg = _cfg()
    report = UploadReport(filename=filename, rows_received=len(raw))
    df = map_columns(raw, report)
    if "transaction_date" not in df.columns:
        raise DataValidationError("No date column. Name it 'date' or 'transaction_date'")
    if "description" not in df.columns:
        if "merchant" not in df.columns:
            raise DataValidationError("No description column. Name it 'description' (or 'merchant')")
        df["description"] = df["merchant"]
    df = _choose_user(df, user_id, report)
    report.user_id = str(df["user_id"].iloc[0])
    df = _accounts(df, report)
    df = _status(df, report)

    stamp = pd.to_datetime(df["transaction_date"], errors="coerce", format="mixed")
    signed = _amounts(df, report)
    bad = stamp.isna() | signed.isna()
    if bad.mean() > cfg["max_bad_row_share"]:
        raise DataValidationError(
            f"{int(bad.sum())} of {len(df)} rows have an unreadable date or amount "
            "(dates like 2025-01-31 or 01/31/2025; amounts like -45.10)")
    report.drop("unreadable date or amount", int(bad.sum()))
    df, stamp, signed = df[~bad].copy(), stamp[~bad], signed[~bad]
    if df.empty:
        raise DataValidationError("No usable rows after cleaning")

    newest_first = _file_is_newest_first(stamp)
    if newest_first:   # bank exports are often newest first: restore within-day order too
        df, stamp, signed = df.iloc[::-1], stamp.iloc[::-1], signed.iloc[::-1]
        report.inferred.append("file was newest-first; rows reversed to chronological order")
    if "transaction_timestamp" in df.columns:   # FLOW_Cast format: order within a day by time
        times = pd.to_datetime(df["transaction_timestamp"], errors="coerce", format="mixed")
        stamp = times.where(times.notna() & (times.dt.normalize() == stamp.dt.normalize()), stamp)
    order = np.lexsort((stamp.to_numpy(), stamp.dt.normalize().to_numpy())) \
        if "transaction_timestamp" in df.columns \
        else np.argsort(stamp.dt.normalize().to_numpy(), kind="stable")
    df, stamp, signed = df.iloc[order], stamp.iloc[order], signed.iloc[order]

    df["description"] = df["description"].fillna("").astype(str).str.strip()
    if "merchant" not in df.columns:
        df["merchant"] = df["description"]
    df["merchant"] = df["merchant"].fillna(df["description"]).astype(str).str.strip()
    text = transaction_text(df)
    df["transaction_type"] = _types(df, signed, text, report).to_numpy()
    df["amount"] = signed.abs().round(2).to_numpy()
    zero = df["amount"] == 0
    report.drop("zero amount", int(zero.sum()))
    df, stamp = df[~zero], stamp[~zero]

    df["transaction_date"] = stamp.dt.normalize().to_numpy()
    df["transaction_timestamp"] = stamp.dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
    if "transaction_id" not in df.columns or df["transaction_id"].isna().any():
        df["transaction_id"] = [f"UP{i:07d}" for i in range(1, len(df) + 1)]
    df["transaction_id"] = df["transaction_id"].astype(str)
    if df["transaction_id"].duplicated().any():
        report.warnings.append("duplicate transaction_id values: later duplicates were dropped")

    cat_cfg = load_config("categorization_config")
    given_cat = df["category"] if "category" in df.columns else pd.Series(np.nan, index=df.index)
    blank = given_cat.isna() | given_cat.astype(str).str.strip().str.lower().isin(
        cat_cfg["missing_category_values"])
    by_type = df["transaction_type"].map(TYPE_CATEGORY)
    rules = pd.Series([category_from_rules(t, cat_cfg) for t in transaction_text(df)],
                      index=df.index)
    df["category"] = given_cat.where(~blank, by_type.fillna(rules)).astype(str).str.strip()
    if blank.any():
        report.inferred.append(f"category for {int(blank.sum())} rows from keyword rules "
                               f"(unmatched spending -> '{cat_cfg['default_category']}')")

    df = df.reset_index(drop=True)
    df["balance_after_transaction"] = _balances(df, current_balance, report).round(2).to_numpy()
    df["currency"] = df["currency"] if "currency" in df.columns else "USD"
    df["source"] = "upload"

    report.rows_used = len(df)
    report.start_date = str(df["transaction_date"].min().date())
    report.end_date = str(df["transaction_date"].max().date())
    report.history_days = int((df["transaction_date"].max() - df["transaction_date"].min()).days) + 1
    keep = ["transaction_id", "user_id", "account_id", "transaction_date", "transaction_timestamp",
            "description", "merchant", "category", "transaction_type", "amount", "currency",
            "status", "balance_after_transaction", "source"]
    return df[keep], report
