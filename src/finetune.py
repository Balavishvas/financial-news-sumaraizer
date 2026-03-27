"""
Fine-tuning a Seq2Seq Transformer (BART or T5) on a financial summarization dataset.

Usage:
    python src/finetune.py --model_name facebook/bart-large-cnn \
                           --output_dir models/bart-financial \
                           --num_train_epochs 3 \
                           --batch_size 4
"""

import argparse
import os
import torch
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)
import evaluate
import numpy as np


# ─────────────────────────────────────────────
# 1.  Dataset helpers
# ─────────────────────────────────────────────

def load_dataset_for_finetuning(dataset_name="cnn_dailymail", config="3.0.0", sample_frac=0.05):
    """
    Load a summarization dataset and optionally sub-sample it.

    For a real financial project you would replace this with:
      • Your scraped financial news corpus, or
      • 'financial_news_summarization' / 'human-centered-summarization/financial-summarization-pegasus'
        if your HF account has access.

    CNN/DailyMail is used here as a publicly available approximation.
    """
    print(f"Loading dataset '{dataset_name}' (config={config}) ...")
    dataset = load_dataset(dataset_name, config)

    # Take a small fraction to keep fine-tuning fast on consumer hardware
    if sample_frac < 1.0:
        n_train = max(100, int(len(dataset["train"]) * sample_frac))
        n_val   = max(50,  int(len(dataset["validation"]) * sample_frac))
        dataset["train"]      = dataset["train"].select(range(n_train))
        dataset["validation"] = dataset["validation"].select(range(n_val))

    print(f"  Train: {len(dataset['train'])} | Validation: {len(dataset['validation'])}")
    return dataset


# ─────────────────────────────────────────────
# 2.  Tokenisation
# ─────────────────────────────────────────────

def build_preprocess_fn(tokenizer, text_col="article", summary_col="highlights",
                        max_input_len=1024, max_target_len=128):
    """Return a tokenisation function compatible with HF datasets .map()."""

    def preprocess(batch):
        # Tokenise articles
        model_inputs = tokenizer(
            batch[text_col],
            max_length=max_input_len,
            truncation=True,
            padding=False,          # DataCollator handles padding
        )
        # Tokenise summaries (labels) — as_target_tokenizer() removed in Transformers 5+
        labels = tokenizer(
            text_target=batch[summary_col],
            max_length=max_target_len,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return preprocess


# ─────────────────────────────────────────────
# 3.  Evaluation (ROUGE)
# ─────────────────────────────────────────────

def build_compute_metrics(tokenizer):
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred

        # Decode predictions
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

        # Replace -100 padding in labels, then decode
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Quick clean-up: strip whitespace
        decoded_preds  = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        result = rouge.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True,
        )
        # Round to 4 decimal places
        return {k: round(v, 4) for k, v in result.items()}

    return compute_metrics


# ─────────────────────────────────────────────
# 4.  Main training routine
# ─────────────────────────────────────────────

def finetune(args):
    # ── Load tokeniser & model ──────────────────────────────────────────────
    print(f"\nLoading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model     = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

    # ── Dataset ─────────────────────────────────────────────────────────────
    raw_dataset = load_dataset_for_finetuning(
        dataset_name=args.dataset,
        config=args.dataset_config,
        sample_frac=args.sample_frac,
    )

    preprocess_fn = build_preprocess_fn(
        tokenizer,
        text_col=args.text_col,
        summary_col=args.summary_col,
    )

    tokenised = raw_dataset.map(
        preprocess_fn,
        batched=True,
        remove_columns=raw_dataset["train"].column_names,
        desc="Tokenising",
    )

    # ── Data Collator ────────────────────────────────────────────────────────
    collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,      # mask padding tokens in loss
        pad_to_multiple_of=8 if torch.cuda.is_available() else None,
    )

    # ── Training arguments ───────────────────────────────────────────────────
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        warmup_steps=200,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        predict_with_generate=True,     # needed for ROUGE on seq2seq
        fp16=torch.cuda.is_available(), # mixed precision on GPU
        report_to="none",               # disable W&B / MLflow for simplicity
    )

    compute_metrics = build_compute_metrics(tokenizer)

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenised["train"],
        eval_dataset=tokenised["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    print("\n🚀  Starting fine-tuning …")
    trainer.train()

    # ── Save final model ─────────────────────────────────────────────────────
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\n✅  Model saved to '{args.output_dir}'")

    # ── Final evaluation ─────────────────────────────────────────────────────
    print("\n📊  Running final evaluation on validation set …")
    results = trainer.evaluate()
    print("Validation ROUGE scores:")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


# ─────────────────────────────────────────────
# 5.  CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune a Seq2Seq model for financial summarization")

    parser.add_argument("--model_name",       default="facebook/bart-large-cnn",
                        help="HuggingFace model name or local path")
    parser.add_argument("--dataset",          default="cnn_dailymail",
                        help="HuggingFace dataset name")
    parser.add_argument("--dataset_config",   default="3.0.0",
                        help="Dataset configuration / version")
    parser.add_argument("--text_col",         default="article",
                        help="Column name for input documents")
    parser.add_argument("--summary_col",      default="highlights",
                        help="Column name for reference summaries")
    parser.add_argument("--sample_frac",      type=float, default=0.05,
                        help="Fraction of dataset to use (0–1)")
    parser.add_argument("--output_dir",       default="models/bart-financial",
                        help="Directory to save the fine-tuned model")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--batch_size",       type=int, default=4)

    args = parser.parse_args()
    finetune(args)
