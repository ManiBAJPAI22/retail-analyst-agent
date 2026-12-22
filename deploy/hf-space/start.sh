#!/usr/bin/env bash
# API on a private port, the UI on the Space's public port.
set -euo pipefail
cd /home/user/app
uv run uvicorn analyst.api.app:app --host 127.0.0.1 --port 8000 &
exec uv run streamlit run src/analyst/ui/app.py --server.port 7860 --server.address 0.0.0.0 \
    --server.headless true --browser.gatherUsageStats false
