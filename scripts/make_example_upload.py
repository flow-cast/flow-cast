"""Write data/sample/new_user_bank_export.csv: a made-up user NOT in the training data.

It is shaped like a plain bank export (Date, Description, Amount, Balance; newest first;
spending negative; no category or type) and differs from the 40 training users: biweekly
pay on Fridays, a different rent and spending mix, and a later date range (2026). It is
synthetic, so it tests the upload path and generalisation to a new pattern, not real-world
accuracy. Deterministic (seed 576).
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "sample" / "new_user_bank_export.csv"
START, END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-11-30")


def main() -> None:
    rng = np.random.default_rng(576)
    rows = []

    def add(day, desc, amount):
        rows.append((day, desc, round(float(amount), 2)))

    for day in pd.date_range(START, END, freq="D"):
        if day.weekday() == 4 and ((day - pd.Timestamp("2026-01-02")).days // 7) % 2 == 0:
            add(day, f"ACME LOGISTICS PAYROLL PPD ID {rng.integers(1000, 9999)}", rng.normal(1985, 25))
        if day.day == 1:
            add(day, "OAKWOOD APTS RENT", -1325.00)
        if day.day == 5:
            add(day, "CITY POWER & LIGHT", -rng.normal(88, 18))
        if day.day == 9:
            add(day, "SPEEDNET INTERNET", -64.99)
        if day.day == 12:
            add(day, "STREAMFLIX SUBSCRIPTION", -15.49)
        if day.day == 20:
            add(day, "METRO MOBILE", -45.00)
        if day.day == 22:
            add(day, "SAFEDRIVE INSURANCE", -112.40)
        if day.day == 2:
            add(day, "TRANSFER TO SAVINGS", -200.00)
        if day.weekday() == 6:
            add(day, "GREEN BASKET GROCERY", -rng.normal(95, 22))
        if rng.random() < 0.35:
            add(day, rng.choice(["CORNER CAFE", "PIZZA PALACE", "NOODLE HOUSE", "BURGER STOP"]),
                -rng.gamma(2.0, 9.0))
        if rng.random() < 0.15:
            add(day, "SHELL FUEL", -rng.normal(42, 8))
        if rng.random() < 0.08:
            add(day, rng.choice(["ONLINE MARKETPLACE", "HOME GOODS STORE"]), -rng.gamma(2.0, 30.0))
        if rng.random() < 0.02:
            add(day, "ONLINE MARKETPLACE REFUND", rng.gamma(2.0, 15.0))
        if day.month == 7 and day.day == 18:
            add(day, "AIRLINE TICKET", -486.20)        # one-off: a real file has surprises too

    df = pd.DataFrame(rows, columns=["date", "Description", "Amount"])
    df["Balance"] = (2400.00 + df["Amount"].cumsum()).round(2)
    df["Date"] = df["date"].dt.strftime("%m/%d/%Y")
    df = df[["Date", "Description", "Amount", "Balance"]].iloc[::-1]   # banks list newest first
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} rows to {OUT}")


if __name__ == "__main__":
    main()
