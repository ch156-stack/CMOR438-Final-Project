FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY scripts/build_nba_service_fixture.py ./scripts/
RUN uv sync --locked --no-dev
RUN .venv/bin/python scripts/build_nba_service_fixture.py artifacts/nba-service-fixture

EXPOSE 8000
CMD [".venv/bin/dsm-project", "serve", "--artifact", "artifacts/nba-service-fixture", "--host", "0.0.0.0", "--port", "8000"]
