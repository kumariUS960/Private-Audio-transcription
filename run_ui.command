#!/bin/bash
# Double-click (macOS) or run ./run_ui.command to start the demo UI against the mock model.
# Opens http://localhost:8501 . Close this Terminal window (or Ctrl+C) to stop both.
cd "$(dirname "$0")"
set -e

if [ ! -d .venv ]; then
  echo "Creating .venv ..."
  python3 -m venv .venv
fi
source .venv/bin/activate
python -c "import streamlit, openai, dotenv, soundfile, fastapi, uvicorn" 2>/dev/null || {
  echo "Installing UI dependencies (first run only) ..."
  pip install -q --upgrade pip
  pip install -q "openai>=1.40" "python-dotenv>=1.0" "soundfile>=0.12" "fastapi>=0.110" "uvicorn>=0.29" "streamlit>=1.35"
}

# Mock model on :8001 (skip if something is already listening there)
if ! curl -s -m 2 http://localhost:8001/health >/dev/null; then
  python gateway/mock_backend.py > /tmp/pat_mock.log 2>&1 &
  MOCK_PID=$!
  trap 'kill $MOCK_PID 2>/dev/null' EXIT
  echo "Mock model started on http://localhost:8001 (log: /tmp/pat_mock.log)"
fi

echo "Starting UI on http://localhost:8501 ..."
streamlit run app/streamlit_app.py --server.port 8501
