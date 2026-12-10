FROM ghcr.io/astral-sh/uv:0.12.16 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md .env.example ./
COPY src ./src
RUN uv sync --locked --extra embeddings --no-dev --no-editable --no-cache
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/app/.venv/bin/llm-gateway", "--embeddings-only"]
CMD ["--port", "14377"]
