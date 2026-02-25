#!/bin/bash
# ============================================================
# Multimodal RAG Agent - Setup & Launch Script
# ============================================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "============================================"
echo "  Multimodal RAG Agent - Setup"
echo "============================================"

# Step 1: Check Python version
echo ""
echo "[1/5] Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "  Found Python $PYTHON_VERSION"

# Step 2: Create virtual environment if not exists
echo ""
echo "[2/5] Setting up virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "  Created .venv"
else
    echo "  .venv already exists"
fi
source .venv/bin/activate

# Step 3: Install dependencies
echo ""
echo "[3/5] Installing dependencies..."
pip install -e ".[dev]" --quiet
echo "  Dependencies installed"

# Step 4: Check .env file
echo ""
echo "[4/5] Checking configuration..."
if [ ! -f ".env" ]; then
    echo ""
    echo "  ⚠️  No .env file found!"
    echo ""
    echo "  Create one by running:"
    echo "    cp .env.example .env"
    echo ""
    echo "  Then edit .env and add your OpenAI API key:"
    echo "    OPENAI_API_KEY=sk-your-actual-key-here"
    echo ""
    echo "  After that, run this script again."
    exit 1
else
    echo "  .env file found"
fi

# Step 5: Create data directories
echo ""
echo "[5/5] Creating data directories..."
mkdir -p data/chromadb data/uploads data/images data/samples
echo "  Data directories ready"

echo ""
echo "============================================"
echo "  Setup Complete!"
echo "============================================"
echo ""
echo "  To start the server:"
echo "    source .venv/bin/activate"
echo "    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"
echo ""
echo "  Then open:"
echo "    API Docs:  http://localhost:8000/docs"
echo "    Health:    http://localhost:8000/health"
echo ""
echo "  To run tests:"
echo "    pytest tests/ -v"
echo ""
