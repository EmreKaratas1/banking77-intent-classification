"""Run a short M4 fine-tuning and memory pilot on the fixed BANKING77 splits."""

import argparse
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from banking77_data import PROJECT_ROOT, SPLIT_SEED, load_training_validation
from run_neural import save_json, seed_everything


MODELS = {
    "bert": "google-bert/bert-base-uncased",
    "distilbert": "distilbert/distilbert-base-uncased",
}
LEARNING_RATE = 2e-5


def make_loader(frame, tokenizer, label_to_id, batch_size, max_length, *, longest_first=False, shuffle=False):
    encoded = tokenizer(frame["text"].tolist(), truncation=True, max_length=max_length)
    examples = [
        {**{key: values[index] for key, values in encoded.items()}, "labels": label_to_id[label]}
        for index, label in enumerate(frame["category"])
    ]
    if longest_first:
        examples.sort(key=lambda row: len(row["input_ids"]), reverse=True)
    return DataLoader(
        examples, batch_size=batch_size, num_workers=0, shuffle=shuffle,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )


def run(args):
    root = args.project_root.resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; check PyTorch or select --device cpu.")
    seed_everything(SPLIT_SEED)
    torch.set_num_threads(4)
    train, validation, labels = load_training_validation(root)
    train = train.groupby("category").sample(n=2, random_state=SPLIT_SEED)
    validation = validation.groupby("category").sample(n=1, random_state=SPLIT_SEED)
    label_to_id = {label: index for index, label in enumerate(labels)}

    model_id = MODELS[args.model]
    cache_dir = root / "11_Model_Cache" / "huggingface"
    print(f"M4 {args.model} | {device} | loading {model_id}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, cache_dir=cache_dir, use_safetensors=True, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id=label_to_id,
    ).to(device)
    training = make_loader(train, tokenizer, label_to_id, args.batch_size, args.max_length, longest_first=True)
    evaluation = make_loader(validation, tokenizer, label_to_id, args.batch_size, args.max_length)
    if args.steps > len(training):
        raise ValueError(f"Only {len(training)} training batches are available in this pilot.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, foreach=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    loss_values = []
    started = perf_counter()
    for step, batch in enumerate(islice(training, args.steps), start=1):
        optimizer.zero_grad(set_to_none=True)
        inputs = {key: value.to(device) for key, value in batch.items()}
        loss = model(**inputs).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        loss.backward()
        optimizer.step()
        loss_values.append(loss.item())
        print(f"Step {step:02d}/{args.steps:02d} | loss {loss_values[-1]:.4f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = perf_counter() - started

    model.eval()
    with torch.inference_mode():
        predictions = torch.cat([
            model(**{k: v.to(device) for k, v in batch.items() if k != "labels"}).logits.cpu()
            for batch in evaluation
        ])
    if predictions.shape != (len(validation), len(labels)) or not torch.isfinite(predictions).all():
        raise RuntimeError("Unexpected validation logit shape or non-finite validation logits.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = root / "10_Experiments" / "Runs" / f"M4_PILOT_{args.model}_s{SPLIT_SEED}_{timestamp}"
    run_dir.mkdir(parents=True)
    metrics = {
        "model_id": model_id, "model_revision": getattr(model.config, "_commit_hash", None),
        "seed": SPLIT_SEED, "pilot_only": True, "test_evaluated": False,
        "device": str(device), "torch": str(torch.__version__), "transformers": transformers.__version__,
        "precision": str(next(model.parameters()).dtype), "batch_size": args.batch_size,
        "max_length": args.max_length, "learning_rate": LEARNING_RATE, "steps": args.steps,
        "training_losses": loss_values, "training_seconds": training_seconds,
        "validation_shape": list(predictions.shape),
    }
    if device.type == "cuda":
        metrics["gpu"] = torch.cuda.get_device_name(device)
        metrics["peak_gpu_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
        metrics["peak_gpu_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 2**20, 2)
        print(f"CUDA peak | {metrics['peak_gpu_allocated_mib']:.2f} MiB allocated | "
              f"{metrics['peak_gpu_reserved_mib']:.2f} MiB reserved")
    save_json(run_dir / "pilot_metrics.json", metrics)
    print(f"M4 PILOT PASSED | {args.steps} steps in {training_seconds:.2f}s | "
          f"validation shape {tuple(predictions.shape)}")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--model", choices=tuple(MODELS), default="bert")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1 or not 2 <= args.max_length <= 512:
        parser.error("Use positive steps and batch size, and a max length between 2 and 512.")
    run(args)
