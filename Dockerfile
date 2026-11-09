FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY configs ./configs
COPY data ./data
COPY artifacts ./artifacts
RUN pip install --no-cache-dir -e .
EXPOSE 8000
CMD ["uvicorn", "flow_cast.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
