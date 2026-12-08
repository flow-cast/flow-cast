.PHONY: install validate preprocess train evaluate evaluate-risk pipeline api lint forecast-csv app
install:
	pip install -r requirements-dev.txt && pip install -e .
validate:
	python scripts/validate_data.py
preprocess:
	python scripts/preprocess_data.py
train:
	python scripts/train_forecasting_model.py
evaluate:
	python scripts/evaluate_model.py
evaluate-risk:
	python scripts/evaluate_risk.py
pipeline:
	python scripts/run_pipeline.py --user-id U001
api:
	uvicorn flow_cast.api.main:app --reload
lint:
	ruff check src scripts

forecast-csv:   # make forecast-csv CSV=path/to/transactions.csv
	python scripts/forecast_from_csv.py $(or $(CSV),data/sample/new_user_bank_export.csv)

app:
	streamlit run frontend/app.py
