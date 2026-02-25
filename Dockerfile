# ══════════════════════════════════════════════════════════════
# Multimodal RAG Agent — Production Docker Image
# Runs both FastAPI backend (8000) and Streamlit frontend (8501)
# ══════════════════════════════════════════════════════════════

# ── Stage 1: Builder ────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install system dependencies for PDF processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY pyproject.toml .
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Runtime ────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Install minimal runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY app/ app/
COPY streamlit_app.py .
COPY pyproject.toml .
COPY .env.example .env.example

# Copy Streamlit config
COPY .streamlit/ .streamlit/

# Create data directories
RUN mkdir -p data/chromadb data/uploads data/images data/samples

# Create startup script
RUN cat > /app/start.sh << 'EOF'
#!/bin/bash
set -e

echo "══════════════════════════════════════════════════"
echo "  Multimodal RAG Agent for Document Intelligence"
echo "══════════════════════════════════════════════════"
echo ""

# Check for API key
if [ -z "$OPENAI_API_KEY" ]; then
    echo "ERROR: OPENAI_API_KEY environment variable is not set."
    echo ""
    echo "Run with:  docker run -e OPENAI_API_KEY=sk-your-key ..."
    echo "Or set it in your .env file and use docker compose."
    exit 1
fi

echo "Starting FastAPI backend on port 8000..."
uvicorn app.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# Wait for backend to be ready
echo "Waiting for backend to initialize..."
for i in $(seq 1 30); do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "Backend is ready!"
        break
    fi
    sleep 1
done

echo "Starting Streamlit dashboard on port 8501..."
streamlit run streamlit_app.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false &
FRONTEND_PID=$!

echo ""
echo "══════════════════════════════════════════════════"
echo "  Services Running:"
echo "    Backend API:   http://localhost:8000"
echo "    Dashboard UI:  http://localhost:8501"
echo "    API Docs:      http://localhost:8000/docs"
echo "══════════════════════════════════════════════════"
echo ""

# Wait for either process to exit
wait -n $BACKEND_PID $FRONTEND_PID
exit $?
EOF

RUN chmod +x /app/start.sh

# Create non-root user
RUN useradd -m -s /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

# Expose both ports
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["/app/start.sh"]
