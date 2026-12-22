"""LoRA fine-tune of a text-to-SQL model with PEFT and TRL's SFTTrainer.

Data: the TPC-DS pairs (training/build_sql_dataset.py, with the reworded
questions from training/paraphrase.py) and BIRD train (training/bird.py),
each example a chat whose last turn is the SQL. Examples are given to TRL as
prompt / completion, so the loss is computed on the SQL only, not on the
long schema prompt. TPC-DS validation pairs (and their rewordings, which
inherit the split) are held out for the evaluation loss.

Runs anywhere PyTorch does: on the GPU through training/modal_app.py, and as
a few-step check on a laptop with a small model before paying for a GPU:

    uv run --extra train python -m training.train_lora \
        --model Qwen/Qwen2.5-Coder-0.5B-Instruct --max-steps 5 --limit 64 --out /tmp/lora-check
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Annotated, Any

import typer

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = Path("adapters/sql-lora")
LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

app = typer.Typer(add_completion=False, help=__doc__)


def load_examples(data_dir: Path, limit: int = 0, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """(train, valid) as prompt / completion records."""
    tpcds = data_dir / "tpcds_sft_para.jsonl"
    if not tpcds.exists():  # rewordings not built yet: the template pairs alone
        tpcds = data_dir / "tpcds_sft.jsonl"
    rows: list[dict[str, Any]] = []
    for path in (tpcds, data_dir / "bird_sft.jsonl"):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    if limit:
        rows = rows[:limit]

    def record(r: dict[str, Any]) -> dict[str, Any]:
        msgs = r["messages"]
        return {"prompt": msgs[:-1], "completion": msgs[-1:], "source": r.get("source", "tpcds")}

    train = [record(r) for r in rows if r.get("split", "train") == "train"]
    valid = [record(r) for r in rows if r.get("split") == "valid"]
    return train, valid


@app.command()
def main(
    model: str = typer.Option("Qwen/Qwen2.5-Coder-7B-Instruct", help="Base model."),
    data_dir: Annotated[Path, typer.Option(help="Directory with the *_sft*.jsonl files.")] = DATA,
    out: Annotated[Path, typer.Option(help="Where to save the adapter.")] = OUT,
    epochs: float = typer.Option(2.0),
    lr: float = typer.Option(1e-4),
    rank: int = typer.Option(16, help="LoRA rank."),
    batch: int = typer.Option(4, help="Per-device batch size."),
    accum: int = typer.Option(4, help="Gradient accumulation steps."),
    max_length: int = typer.Option(4096, help="Longest tokenised example kept."),
    max_steps: int = typer.Option(-1, help="Stop after this many steps (a quick check)."),
    limit: int = typer.Option(0, help="Use only this many examples (a quick check)."),
) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    train, valid = load_examples(data_dir, limit)
    print(f"train examples: {len(train)}, valid: {len(valid)}")
    cuda = torch.cuda.is_available()
    config = SFTConfig(
        output_dir=str(out),
        num_train_epochs=epochs,
        max_steps=max_steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0 if max_steps > 0 else 30,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        gradient_accumulation_steps=accum,
        gradient_checkpointing=cuda,
        bf16=cuda,
        max_length=max_length,
        completion_only_loss=True,
        packing=False,
        eval_strategy="steps" if valid else "no",
        eval_steps=100,
        logging_steps=10,
        save_strategy="no",  # the adapter is saved once, at the end
        report_to="none",
        model_init_kwargs={"dtype": torch.bfloat16 if cuda else torch.float32},
    )
    lora = LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=LORA_MODULES,
    )
    trainer = SFTTrainer(
        model=model, args=config, peft_config=lora,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(valid) if valid else None,
    )
    result = trainer.train()
    metrics: dict[str, Any] = {"train": result.metrics}
    if valid:
        metrics["eval"] = trainer.evaluate()
    trainer.save_model(str(out))
    meta = {"base_model": model, "epochs": epochs, "lr": lr, "rank": rank,
            "effective_batch": batch * accum, "max_length": max_length,
            "train_examples": len(train), "valid_examples": len(valid), "metrics": metrics}
    (out / "training_run.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    app()
