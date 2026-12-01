"""Fine-tune MarianMT on the parallel corpus with LoRA.

Usage:
    python -m src.train --train data/processed/train.csv --valid data/processed/valid.csv \
        --out checkpoints/lora --epochs 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

IGNORE_INDEX = -100


def decode(ids, tokenizer) -> list[str]:
    ids = np.where(np.asarray(ids) != IGNORE_INDEX, ids, tokenizer.pad_token_id)
    return tokenizer.batch_decode(ids, skip_special_tokens=True)


def compute_metrics(eval_prediction, tokenizer) -> dict:
    import sacrebleu

    predictions, labels = eval_prediction
    if isinstance(predictions, tuple):
        predictions = predictions[0]

    hypotheses = decode(predictions, tokenizer)
    references = decode(labels, tokenizer)
    return {
        "bleu": round(sacrebleu.corpus_bleu(hypotheses, [references]).score, 4),
        "chrf": round(sacrebleu.corpus_chrf(hypotheses, [references], word_order=2).score, 4),
    }


def load_split(path: str | Path, tokenizer, max_length: int, limit: int | None = None):
    from datasets import Dataset

    frame = pd.read_csv(path)
    missing = {"source_en", "target_id"} - set(frame.columns)
    if missing:
        raise ValueError(f"kolom wajib tidak ditemukan: {sorted(missing)}")
    frame = frame.dropna(subset=["source_en", "target_id"]).reset_index(drop=True)
    if limit:
        frame = frame.head(limit)

    dataset = Dataset.from_pandas(frame[["source_en", "target_id"]], preserve_index=False)

    def preprocess(batch):
        inputs = tokenizer(batch["source_en"], max_length=max_length, truncation=True)
        targets = tokenizer(text_target=batch["target_id"], max_length=max_length, truncation=True)
        inputs["labels"] = targets["input_ids"]
        return inputs

    return dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)


def train(
    train_csv: str | Path,
    valid_csv: str | Path,
    out_dir: str | Path,
    base_model: str = "Helsinki-NLP/opus-mt-en-id",
    epochs: float = 3,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    max_length: int = 128,
    lora_r: int = 16,
    lora_alpha: int = 32,
    seed: int = 13,
    limit: int | None = None,
) -> dict:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        DataCollatorForSeq2Seq,
        MarianMTModel,
        MarianTokenizer,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        set_seed,
    )

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} | base_model={base_model}")

    tokenizer = MarianTokenizer.from_pretrained(base_model)
    model = MarianMTModel.from_pretrained(base_model)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        ),
    )
    model.print_trainable_parameters()

    train_dataset = load_split(train_csv, tokenizer, max_length, limit)
    valid_dataset = load_split(valid_csv, tokenizer, max_length, limit)
    print(f"train_rows={len(train_dataset)} | valid_rows={len(valid_dataset)}")

    out_path = Path(out_dir)
    arguments = Seq2SeqTrainingArguments(
        output_dir=str(out_path / "trainer"),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        predict_with_generate=True,
        generation_max_length=max_length,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="chrf",
        greater_is_better=True,
        fp16=device == "cuda",
        report_to="none",
        seed=seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
        compute_metrics=lambda prediction: compute_metrics(prediction, tokenizer),
    )

    trainer.train()
    metrics = trainer.evaluate()

    out_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    with open(out_path / "valid_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(f"valid_metrics={json.dumps(metrics)}")
    print(f"adapter_saved={out_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MarianMT with LoRA on a parallel corpus.")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--valid", default="data/processed/valid.csv")
    parser.add_argument("--out", default="checkpoints/lora", help="adapter output directory")
    parser.add_argument("--base-model", default="Helsinki-NLP/opus-mt-en-id")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N rows per split")
    args = parser.parse_args()

    train(
        args.train,
        args.valid,
        args.out,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
