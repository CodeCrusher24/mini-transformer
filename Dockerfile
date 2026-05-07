# ── Stage 1: Builder ───────────────────────────────────────────────────────
# We use a slim Python image and install deps in a separate layer so the
# final image stays lean and rebuilds are fast (deps cached unless
# requirements.txt changes).
FROM python:3.11-slim AS builder

WORKDIR /app

# System deps for PyTorch CPU build
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Copy only requirements first (layer-cache trick)
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt


# ── Stage 2: Runtime ──────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application code
COPY transformer.py .

# Copy static frontend files; Flask serves them from ./static
COPY static/ ./static/



# Expose Flask port
EXPOSE 5000

# Health-check so docker-compose / orchestrators know when we're ready
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/api/status')"

# Run the server
CMD ["python", "transformer.py"]