# Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
make install                                           # requirements-dev + editable install
make validate && make preprocess && make train
make pipeline                                          # run all four stages for U001
make api                                               # http://localhost:8000/docs
```
Requires Python ≥ 3.10.
