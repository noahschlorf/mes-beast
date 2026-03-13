FROM python:3.11-slim

WORKDIR /app

# Copy all source first (needed for setuptools to resolve the package)
COPY pyproject.toml .
COPY engine/ engine/
COPY strategies/ strategies/
COPY live/ live/
COPY strategies.toml .

# Install the package with live extras
RUN pip install --no-cache-dir ".[live]"

# Data volume mount point
VOLUME /data
ENV DATA_DIR=/data
ENV PORT=8080

EXPOSE 8080

CMD ["python", "-m", "live.runner", "--data-dir", "/data"]
