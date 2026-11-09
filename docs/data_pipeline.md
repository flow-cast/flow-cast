# Data pipeline

`raw/` (read-only) → `validator` → `cleaner` → `interim/` → `processed/` → feature builders → `features/`.

- **Validation** (`data/validator.py`): required columns per dataset (`data/schemas.py`); warnings for nulls,
  duplicate ids, negative amounts.
- **Cleaning** (`data/cleaner.py`): drop duplicates, keep `completed` transactions, active schedule rows, positive amounts.
- **Features** (`features/`): transaction, user and lagged-cashflow features. `scripts/preprocess_data.py` writes
  `cleaned_*.csv` to `interim/` and `processed/`, and `*_features.csv` to `features/`.
- **Split** (`data/splitter.py`): per user, the last N days are the test set. Never shuffled.
