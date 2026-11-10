"""Decide the final category of each transaction.

Order of preference:
1. the category already in the data (when it is valid),
2. the ML model, if one was supplied,
3. keyword rules from configs/categorization_config.yaml,
4. the default category ("Other").
"""
import pandas as pd

from flow_cast.common.paths import load_config


def transaction_text(df: pd.DataFrame) -> pd.Series:
    """Merchant and description joined into one lowercase text field."""
    merchant = df["merchant"] if "merchant" in df.columns else ""
    description = df["description"] if "description" in df.columns else ""
    text = merchant.fillna("").astype(str) + " " + description.fillna("").astype(str)
    return text.str.lower().str.strip()


def has_category(df: pd.DataFrame, config: dict) -> pd.Series:
    """True where the category column holds a real value."""
    cleaned = df["category"].astype(str).str.strip().str.lower()
    return df["category"].notna() & ~cleaned.isin(config["missing_category_values"])


def category_from_rules(text: str, config: dict) -> str:
    """First keyword match wins; unmatched text becomes the default category."""
    for category, keywords in config["fallback_rules"].items():
        if any(keyword in text for keyword in keywords):
            return category
    return config["default_category"]


def add_final_category(df: pd.DataFrame, model=None, config: dict | None = None) -> pd.DataFrame:
    """Return a copy of df with a `final_category` column."""
    config = config or load_config("categorization_config")
    out = df.copy()
    out["final_category"] = out["category"]

    missing = ~has_category(out, config)
    if not missing.any():
        return out

    texts = transaction_text(out[missing])
    if model is not None:
        out.loc[missing, "final_category"] = model.predict(texts)
    else:
        out.loc[missing, "final_category"] = texts.apply(lambda t: category_from_rules(t, config))
    return out
