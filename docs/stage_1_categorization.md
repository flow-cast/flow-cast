# Stage 1 — Categorization: where is the money going?

`TransactionClassifier` maps `transaction_type` to a flow class (INCOME / EXPENSE / TRANSFER / REFUND / OTHER) and
`category` to a group (fixed / essential / discretionary ...), both from `configs/categorization_config.yaml`.

Why these rules: transfers move money between the user's own accounts, so they are **not** income or spending;
refunds are inflows but **not** income. Only the checking account is analysed (savings rows are the mirror leg of
transfers). `net_cashflow = income + refunds − expenses`.

Outputs: classified transactions, expense totals per category with share, and summary totals.
