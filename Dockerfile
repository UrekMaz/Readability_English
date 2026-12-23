# Levelling interface only, CPU.
#   docker build -t readability .
#   docker run -p 5050:5050 --env-file .env readability
FROM python:3.12-slim
RUN pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups
COPY data data
COPY features features
COPY dashboard dashboard
# Bake the models in so the container starts offline.
RUN uv run --no-sync python -m dashboard download
EXPOSE 5050
CMD ["uv", "run", "--no-sync", "python", "-m", "dashboard", "serve", "--host", "0.0.0.0"]
