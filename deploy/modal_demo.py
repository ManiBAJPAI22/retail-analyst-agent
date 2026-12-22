"""The public demo on Modal: API and chat UI in one small CPU container.

Hugging Face now requires a paid plan for Docker Spaces on its free CPU tier,
so the demo runs on Modal next to its model server (training/modal_app.py::
serve_demo, an L4 that sleeps between visits). Cost controls:

* the image is built from the public GitHub repository at a pinned commit,
  never from a local folder, so no local file (such as .env) can end up in it;
* at most one container, asleep 5 minutes after the last request;
* warehouse questions only (REVIEWS_ENABLED=false: the review data is for
  research use);
* 15 questions per UTC day, counted in a Modal Dict so a restart cannot reset
  the count.

    DEMO_COMMIT=<pushed sha> modal deploy deploy/modal_demo.py
    modal app stop retail-demo --yes
"""

from __future__ import annotations

import os
import subprocess

import modal

REPO = "https://github.com/ManiBAJPAI22/retail-analyst-agent.git"
COMMIT = os.environ.get("DEMO_COMMIT", "")
MODEL_URL = "https://manibajpai22--retail-sql-serve-demo.us-east.modal.run/v1"
MODAL_VERSION = "1.7.1"  # the client inside the app, for the Dict counter

if not COMMIT and modal.is_local():
    raise SystemExit("set DEMO_COMMIT to the pushed commit the demo should run")

app = modal.App("retail-demo")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("uv")
    .run_commands(
        f"git clone {REPO} /app && cd /app && git checkout {COMMIT}",
        "cd /app && uv sync --extra api --extra ui --no-dev",
        f"cd /app && uv pip install --python .venv/bin/python modal=={MODAL_VERSION}",
        # The warehouse is generated (DuckDB's TPC-DS generator, seconds), not shipped.
        "cd /app && .venv/bin/python data/tpcds_load.py",
        # The small embedding model used to retrieve schema, fetched at build time.
        "cd /app && EMBED_DEVICE=cpu .venv/bin/python -c "
        "'from analyst.retrieval.embed import Embedder; Embedder()._dense'",
    )
    .env({
        "LLM_PROVIDER": "vllm",
        "VLLM_BASE_URL": MODEL_URL,
        "REVIEWS_ENABLED": "false",
        "DEMO_DAILY_QUESTIONS": "15",
        "DEMO_COUNTER_DICT": "retail-demo-daily-questions",
        "EMBED_DEVICE": "cpu",
    })
)


@app.function(
    image=image, cpu=2, memory=4096, timeout=3600,
    max_containers=1, scaledown_window=300,
    secrets=[modal.Secret.from_name("vllm-key")],  # VLLM_API_KEY for the model server
)
@modal.concurrent(max_inputs=20)
@modal.web_server(port=8501, startup_timeout=300)
def web() -> None:
    """The API on a private port, the Streamlit UI on the public one."""
    subprocess.Popen(
        ".venv/bin/uvicorn analyst.api.app:app --host 127.0.0.1 --port 8000 & "
        "exec .venv/bin/streamlit run src/analyst/ui/app.py --server.port 8501 "
        "--server.address 0.0.0.0 --server.headless true "
        "--browser.gatherUsageStats false",
        shell=True, cwd="/app",
    )
