# Dockerfile

# Base image with uv and Python 3.11
FROM ghcr.io/astral-sh/uv:python3.11-slim

WORKDIR /app

# Copy only project metadata first (better layer caching)
COPY pyproject.toml uv.lock* ./

# Install dependencies into a local .venv (no dev deps)
RUN uv sync --frozen --no-dev

# Copy application code and model artifacts
COPY app ./app
COPY models ./models

# Make the .venv the default Python environment
ENV PATH="/app/.venv/bin:$PATH"

# Expose FastAPI port
EXPOSE 8000

# Start FastAPI with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
