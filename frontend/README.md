# Frontend

Streamlit dashboard for FLOW_Cast. From the project root, with the project installed
(`make install`) and the model trained (`make train`):

```bash
make app            # = streamlit run frontend/app.py
```

- **Sample users:** pick one of the users in `data/raw`.
- **Upload CSV:** forecast your own transactions, with optional balance, reserve, income, rent
  and forecast length. One person per file. Format: `docs/upload_format.md`.

The app calls the Python pipeline in-process, so the API server does not need to be running.
It only renders results: forecasting and risk logic stay in `src/flow_cast`.

| File | Contents |
|---|---|
| `app.py` | page layout and controls |
| `view_model.py` | formatting and the balance history/forecast series |
| `charts.py` | Altair charts |
| `style.css` | layout styling; fonts and colours are in `.streamlit/config.toml` |
