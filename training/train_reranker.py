"""Fine-tune the review reranker (a cross-encoder) on generated question/review pairs.

Base model `BAAI/bge-reranker-base`. Each training example is a question,
the review it was written from, and three negatives (two hard ones from
dense search, one random; training/build_rerank_pairs.py), trained with
sentence-transformers' MultipleNegativesRankingLoss, which also uses the
other examples in a batch as negatives. Small enough to train on a laptop
GPU in minutes; on this 16 GB laptop it ran out of GPU memory at batch 16
and crawled at batch 4 under memory pressure, so it runs on Modal
(training/modal_app.py::reranker).

    uv run python -m training.train_reranker
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import typer

HERE = Path(__file__).parent
PAIRS = HERE / "data" / "rerank_pairs.jsonl"
OUT = HERE.parent / "adapters" / "reranker-ft"
BASE = "BAAI/bge-reranker-base"

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(epochs: float = typer.Option(1.0), batch: int = typer.Option(16),
         lr: float = typer.Option(2e-5), seed: int = typer.Option(7),
         pairs: str = typer.Option(str(PAIRS), help="Training pairs file."),
         out: str = typer.Option(str(OUT), help="Where to save the model.")) -> None:
    from datasets import Dataset
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.losses import MultipleNegativesRankingLoss

    rows = [json.loads(line) for line in Path(pairs).read_text().splitlines() if line.strip()]
    random.Random(seed).shuffle(rows)
    data = Dataset.from_list([{"question": r["question"], "positive": r["positive"],
                               **{f"negative_{i + 1}": n for i, n in enumerate(r["negatives"])}}
                              for r in rows])
    model = CrossEncoder(BASE, max_length=256)
    args = CrossEncoderTrainingArguments(
        output_dir=out, num_train_epochs=epochs, per_device_train_batch_size=batch,
        learning_rate=lr, warmup_steps=10, logging_steps=10, save_strategy="no",
        report_to="none", seed=seed,
    )
    trainer = CrossEncoderTrainer(model=model, args=args, train_dataset=data,
                                  loss=MultipleNegativesRankingLoss(model))
    result = trainer.train()
    model.save_pretrained(out)
    meta = {"base": BASE, "examples": len(rows), "epochs": epochs, "batch": batch, "lr": lr,
            "train": result.metrics}
    (Path(out) / "training_run.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    app()
