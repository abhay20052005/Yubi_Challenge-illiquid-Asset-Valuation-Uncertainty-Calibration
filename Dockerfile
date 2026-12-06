# syntax=docker/dockerfile:1
# ---- stage 1: build the React frontend (exact versions from package-lock.json via npm ci) ----
FROM node:22.12.0-bookworm-slim AS frontend
WORKDIR /fe
COPY src/frontend/package.json src/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY src/frontend/ ./
RUN npm run build

# ---- stage 2: slim Python runtime (hash-verified, fully pinned lockfile) ----
FROM python:3.11.9-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONPATH=/app/src OMP_NUM_THREADS=2
WORKDIR /app
COPY requirements.lock pyproject.toml ./
RUN pip install --require-hashes --no-deps -r requirements.lock
COPY src/ src/
COPY tests/ tests/
COPY --from=frontend /fe/dist src/frontend/dist
RUN useradd --create-home --uid 10001 app && chown -R app:app /app/src/results /app/src/data
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=90s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health').status==200 else 1)"
ENTRYPOINT ["python", "-m", "illiquid_pricer"]
CMD ["run"]
