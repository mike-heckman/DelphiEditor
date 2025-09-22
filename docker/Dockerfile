# Dockerfile for Delphi MCP Document Management System
FROM python:3.13-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install --no-cache-dir uv

# Set working directory
WORKDIR /app

# Copy project files and uv lockfile (build context is parent directory)
COPY pyproject.toml /app/
COPY uv.lock /app/
COPY README.md /app/
COPY delphi/ /app/delphi/

# Install Python dependencies using uv
RUN uv sync --no-install-project --no-editable && \
    uv pip install --system -e .

# Copy environment configuration
COPY .env /app/.env

# Set environment variables
ENV PYTHONPATH=/app \
    CHROMA_CLIENT_HOST=chromadb \
    CHROMA_CLIENT_PORT=8000

# Expose port (though MCP uses stdin/stdout, not HTTP)
# This container communicates via stdio

# Default command to run MCP server
CMD ["python3", "-m", "delphi.mcpserver"]
