"""GPU jobs on Modal: LoRA training and vLLM serving.

Nothing here runs without an explicit command, and every GPU second is
billed to the Modal workspace (H100 about $4.29/hour at the time of writing).

One Modal Volume (`retail-sql`) holds the training data (`/vol/data`), the
adapters (`/vol/adapters`) and the Hugging Face cache (`/vol/hf`), so the
base model is downloaded once.

    # 1. upload the data built locally (training/build_sql_dataset.py, paraphrase.py, bird.py)
    modal volume put retail-sql training/data/tpcds_sft_para.jsonl /data/
    modal volume put retail-sql training/data/bird_sft.jsonl /data/

    # 2. a short probe to measure speed (and so cost), then the full run
    modal run training/modal_app.py::train --max-steps 20 --out probe
    modal run training/modal_app.py::train

    # 3. serve the base model ("base") and the adapter ("sql") with vLLM;
    #    needs a Modal secret `vllm-key` holding VLLM_API_KEY (same value in .env)
    modal deploy training/modal_app.py      # prints the URL of `serve`
    # Do NOT `modal app stop retail-sql`: the app also holds serve_demo, the public
    # demo's model server. Servers stop billing on their own when idle (serve after
    # 5 minutes, serve_demo after 2); to end one at once, stop its container:
    modal container list
    modal container stop <container id> --yes

Training and serving use separate images: the trainer pins the versions the
laptop check ran with; vLLM pins its own torch and transformers.
"""

from __future__ import annotations

import os
import subprocess

import modal

APP = "retail-sql"
BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
LORA_RANK = 16
GPU = "H100"

app = modal.App(APP)
volume = modal.Volume.from_name(APP, create_if_missing=True)

_train_deps = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.16.0", "transformers==5.27.1", "peft==0.22.0", "trl==1.20.0",
        "accelerate==1.16.0", "datasets==5.2.0", "typer>=0.12",
    )
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)
# Local source goes last: Modal adds it at container start, after the built layers.
train_image = _train_deps.add_local_python_source("training")

reranker_image = (
    _train_deps.uv_pip_install("sentence-transformers==6.3.0")
    .add_local_python_source("training")
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.35.0")
    .env({"HF_HOME": "/vol/hf"})
)


@app.function(image=train_image, gpu=GPU, volumes={"/vol": volume}, timeout=6 * 3600)
def train(epochs: float = 2.0, max_steps: int = -1, out: str = "sql-lora") -> None:
    """LoRA fine-tune on the GPU; the adapter lands in /vol/adapters/<out>."""
    cmd = ["python", "-m", "training.train_lora", "--model", BASE_MODEL,
           "--data-dir", "/vol/data", "--out", f"/vol/adapters/{out}",
           "--epochs", str(epochs), "--max-steps", str(max_steps), "--rank", str(LORA_RANK)]
    try:
        subprocess.run(cmd, check=True)
    finally:
        volume.commit()  # keep the HF cache (and any adapter) even if training fails


def _vllm_command() -> list[str]:
    return [
        "vllm", "serve", BASE_MODEL, "--served-model-name", "base",
        "--enable-lora", "--lora-modules", "sql=/vol/adapters/sql-lora",
        "--max-lora-rank", str(LORA_RANK), "--max-model-len", "8192",
        "--api-key", os.environ["VLLM_API_KEY"], "--host", "0.0.0.0", "--port", "8000",
    ]


@app.function(
    image=vllm_image, gpu=GPU, volumes={"/vol": volume}, timeout=3600,
    scaledown_window=300,  # stop the GPU 5 minutes after the last request
    secrets=[modal.Secret.from_name("vllm-key")],
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=1200)
def serve() -> None:
    """OpenAI-compatible vLLM server: model "base" and LoRA adapter "sql" (measurements)."""
    subprocess.Popen(_vllm_command())


# The public demo's server: a 24 GB L4 (about a fifth of the H100's rate), never more
# than one container, asleep two minutes after the last request. Together with the API's
# daily question cap this bounds what visitors can spend.
@app.function(
    image=vllm_image, gpu="L4", volumes={"/vol": volume}, timeout=3600,
    scaledown_window=120, max_containers=1,
    secrets=[modal.Secret.from_name("vllm-key")],
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=8000, startup_timeout=1200)
def serve_demo() -> None:
    """The same server as `serve`, sized and capped for the hosted demo."""
    subprocess.Popen(_vllm_command())


@app.function(image=reranker_image, gpu=GPU, volumes={"/vol": volume}, timeout=3600)
def reranker(epochs: float = 1.0, batch: int = 16) -> list[dict]:
    """Fine-tune the review reranker, then score base and fine-tuned on the exported candidates."""
    import json
    from pathlib import Path

    from training.rerank_score import score

    out = "/vol/adapters/reranker-ft"
    subprocess.run(["python", "-m", "training.train_reranker", "--pairs",
                    "/vol/data/rerank_pairs.jsonl", "--out", out, "--epochs", str(epochs),
                    "--batch", str(batch)], check=True)
    volume.commit()
    candidates = json.loads(Path("/vol/data/rerank_candidates.json").read_text())
    rows = score(candidates, {"base reranker": "BAAI/bge-reranker-base",
                              "fine-tuned reranker": out})
    print("RERANK_RESULTS " + json.dumps(rows))  # captured by the local run's log
    return rows


@app.function(image=reranker_image, gpu=GPU, volumes={"/vol": volume}, timeout=1800)
def score_rerankers(
    candidates_file: str = "/vol/data/rerank_candidates_filtered.json",
) -> list[dict]:
    """Score the base and the already fine-tuned reranker on an exported candidates file."""
    import json
    from pathlib import Path

    from training.rerank_score import score

    rows = score(json.loads(Path(candidates_file).read_text()),
                 {"base reranker": "BAAI/bge-reranker-base",
                  "fine-tuned reranker": "/vol/adapters/reranker-ft"})
    print("RERANK_RESULTS " + json.dumps(rows))
    return rows
