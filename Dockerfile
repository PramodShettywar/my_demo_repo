# Stage 1: compile the React dashboard
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python API that also serves the dashboard
FROM python:3.13-slim
# OpenMP runtime needed by LightGBM and XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY reports/ reports/
COPY --from=web /web/dist frontend/dist
COPY scripts/docker-entrypoint.sh /usr/local/bin/entrypoint
# Run as an unprivileged user that owns only the folders it writes to
RUN useradd --create-home app && mkdir -p data artifacts && chown -R app data artifacts reports && chmod 755 /usr/local/bin/entrypoint
USER app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m \
  CMD python -c "import urllib.request as u; assert b'\"ready\"' in u.urlopen('http://127.0.0.1:8000/api/v1/health').read()"
ENTRYPOINT ["entrypoint"]
