# ── Stage 1: build React backtest dashboard ───────────────────────────────────
FROM node:22-alpine AS dashboard-builder

WORKDIR /app/dashboard

COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci

COPY dashboard/ ./
RUN npm run build


# ── Stage 2: Python runtime ───────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="QuantTrader" \
      org.opencontainers.image.description="Live BTC/USDT trading terminal with paper trading and backtesting" \
      org.opencontainers.image.source="https://github.com/ProbotisOP/QuantTrader" \
      org.opencontainers.image.licenses="MIT"

# QT_BIND_HOST states what CMD actually does (uvicorn --host 0.0.0.0) so the
# config cannot claim loopback while listening on every interface. Pine
# execution consequently refuses non-local callers until QT_PINE_API_TOKEN is
# set — see api/routes.py.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    QT_BIND_HOST=0.0.0.0

WORKDIR /app

# matplotlib (Telegram chart images) needs these at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libfreetype6 \
        libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
COPY --from=dashboard-builder /app/static/backtest ./static/backtest

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/status')"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
