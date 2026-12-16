# BRIDGE trabecular bone analysis dashboard — v1
#
# Build:  docker build -t bridge .
# Run:    docker run -d --name bridge -p 8501:8501 --env-file .env \
#             -v bridge-usage:/app/data/usage --restart unless-stopped bridge
# Open:   http://localhost:8501
#
# The same file builds on a PC (x86-64) and on a Jetson (arm64).

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TRABECULAR_EDITION=v1

WORKDIR /app

# Install dependencies first so code changes do not re-install them.
COPY requirements.txt .
# A C++ compiler is needed where a library has no ready-made wheel for the
# platform (pyamg on arm64, e.g. a Jetson); it is removed after the install.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && pip install -r requirements.txt \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY . .

# Run as an ordinary user; the usage log lives in a volume.
RUN useradd --create-home appuser \
    && mkdir -p /app/data/usage \
    && chown -R appuser /app/data
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
