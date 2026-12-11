"""Fine-tune and validate the M4 transformer on the fixed BANKING77 splits."""

import argparse
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import transformers
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from banking77_data import PROJECT_ROOT, SPLIT_HASHES, SPLIT_SEED, load_training_validation
from run_neural import save_json, seed_everything
from smoke_transformer import LEARNING_RATE, MODELS, make_loader


BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


def train_epoch(model, loader, optimizer, scheduler, device, accumulation_steps, epoch, *, scaler=None):
    if scaler is None:
        scaler = torch.amp.GradScaler(device.type, enabled=False)
    use_amp = scaler.is_enabled()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = samples_seen = updates = 0
    group_size = loader.batch_size * accumulation_steps
    total_samples = len(loader.dataset)
    total_updates = math.ceil(len(loader) / accumulation_steps)
    for step, batch in enumerate(loader, start=1):
        labels = batch["labels"]
        if (step - 1) % accumulation_steps == 0:
            group_samples = min(group_size, total_samples - samples_seen)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {step}.")
        scaler.scale(loss * (len(labels) / group_samples)).backward()
        samples_seen += len(labels)
        loss_sum += loss_value * len(labels)
        if step % accumulation_steps == 0 or step == len(loader):
            scale_before = scaler.get_scale()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() < scale_before:
                print(f"Epoch {epoch} | FP16 gradient overflow at batch {step}; update skipped", flush=True)
                continue
            scheduler.step()
            updates += 1
            if updates == 1 or updates % 50 == 0:
                print(f"Epoch {epoch} | update {updates}/{total_updates} | "
                      f"train loss {loss_sum / samples_seen:.4f}", flush=True)
    return loss_sum / samples_seen, updates


@torch.inference_mode()
def evaluate(model, loader, expected_labels, device, num_labels):
    model.eval()
    loss_sum = 0.0
    predicted, targets = [], []
    for batch in loader:
        outputs = model(**{key: value.to(device) for key, value in batch.items()})
        loss = outputs.loss.item()
        if not math.isfinite(loss) or not torch.isfinite(outputs.logits).all().item():
            raise RuntimeError("Validation produced non-finite losses or logits.")
        loss_sum += loss * len(batch["labels"])
        targets.extend(batch["labels"].tolist())
        predicted.extend(outputs.logits.argmax(dim=1).tolist())
    if targets != expected_labels:
        raise RuntimeError("Validation predictions do not align with the fixed validation rows.")
    return predicted, {
        "validation_loss": loss_sum / len(targets),
        "validation_accuracy": float(accuracy_score(targets, predicted)),
        "validation_macro_f1": float(f1_score(
            targets, predicted, labels=list(range(num_labels)), average="macro", zero_division=0,
        )),
    }


def run(args):
    root = args.project_root.resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check PyTorch or use --device cpu.")
    seed_everything(args.seed)
    torch.set_num_threads(4)
    train, validation, labels = load_training_validation(root, args.fraction)
    label_to_id = {label: index for index, label in enumerate(labels)}
    expected_labels = validation["category"].map(label_to_id).tolist()

    source = MODELS[args.model]
    revision = args.revision or (BERT_REVISION if args.model == "bert" else "main")
    cache_dir = root / "11_Model_Cache" / "huggingface"
    print(f"M4 {args.model} | {device} | loading {source} at {revision}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, cache_dir=cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, revision=revision, cache_dir=cache_dir, use_safetensors=True,
        num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label_to_id,
    ).to(device)
    train_loader = make_loader(train, tokenizer, label_to_id, args.batch_size, args.max_length, shuffle=True)
    val_loader = make_loader(validation, tokenizer, label_to_id, args.batch_size, args.max_length)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01, foreach=False)
    total_updates = math.ceil(len(train_loader) / args.accumulation_steps) * args.epochs
    warmup_updates = total_updates // 10
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_updates, total_updates)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = root / "10_Experiments" / "Runs" / (
        f"M4_{args.model}_{int(args.fraction * 100):03d}pct_s{args.seed}_{timestamp}"
    )
    run_dir.mkdir(parents=True)
    save_json(run_dir / "config.json", {
        "experiment": "M4", "model_id": source,
        "model_revision": getattr(model.config, "_commit_hash", None) or revision,
        "training_fraction": args.fraction, "training_samples": len(train),
        "validation_samples": len(validation), "number_of_classes": len(labels),
        "batch_size": args.batch_size, "max_length": args.max_length,
        "accumulation_steps": args.accumulation_steps,
        "effective_batch_size": args.batch_size * args.accumulation_steps,
        "learning_rate": LEARNING_RATE, "optimizer": "AdamW", "weight_decay": 0.01,
        "schedule": "linear with warmup", "warmup_updates": warmup_updates,
        "planned_optimizer_updates": total_updates, "epochs": args.epochs,
        "precision": str(next(model.parameters()).dtype), "trainable_parameters": trainable,
        "model_seed": args.seed, "split_seed": SPLIT_SEED, "data_sha256": SPLIT_HASHES,
        "checkpoint_selection": "minimum validation loss", "device": str(device),
        "environment": {
            "python": platform.python_version(), "transformers": transformers.__version__,
            "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    })
    save_json(run_dir / "label_map.json", label_to_id)
    train[["sample_id", "category"]].to_csv(run_dir / "training_subset.csv", index=False)
    print(f"Train {len(train):,} | Validation {len(validation):,} | Classes {len(labels)} | "
          f"{args.epochs} epochs | effective batch {args.batch_size * args.accumulation_steps}")
    print(f"Results: {run_dir}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    history = []
    best = {"validation_loss": math.inf}
    best_predictions = []
    checkpoint = run_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        epoch_started = perf_counter()
        train_loss, updates = train_epoch(model, train_loader, optimizer, scheduler, device,
                                         args.accumulation_steps, epoch)
        predictions, scores = evaluate(model, val_loader, expected_labels, device, len(labels))
        row = {"epoch": epoch, "training_loss": train_loss, "optimizer_updates": updates,
               **scores, "epoch_seconds": perf_counter() - epoch_started}
        if scores["validation_loss"] < best["validation_loss"]:
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
            best = scores | {"best_epoch": epoch}
            best_predictions = predictions
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"Epoch {epoch:02d} | val loss {scores['validation_loss']:.4f} | "
              f"val acc {scores['validation_accuracy']:.2%} | val F1 {scores['validation_macro_f1']:.4f} | "
              f"{row['epoch_seconds']:.1f}s", flush=True)

    training_seconds = perf_counter() - started
    pd.DataFrame({
        "sample_id": validation["sample_id"], "true_label": validation["category"],
        "predicted_label": [labels[index] for index in best_predictions],
    }).to_csv(run_dir / "validation_predictions.csv", index=False)
    save_json(run_dir / "validation_class_report.json", classification_report(
        expected_labels, best_predictions, labels=list(range(len(labels))), target_names=labels,
        zero_division=0, output_dict=True,
    ))
    memory = {}
    if device.type == "cuda":
        memory = {
            "peak_gpu_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
            "peak_gpu_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2),
        }
        print(f"CUDA peak | {memory['peak_gpu_allocated_mib']:.2f} MiB allocated | "
              f"{memory['peak_gpu_reserved_mib']:.2f} MiB reserved")
    save_json(run_dir / "metrics.json", {
        **best, "epochs_completed": len(history),
        "training_seconds_including_epoch_validation": training_seconds,
        "model_bytes": checkpoint.stat().st_size, "test_evaluated": False, **memory,
    })
    print(f"M4 COMPLETE | Best epoch {best['best_epoch']} | "
          f"Validation accuracy {best['validation_accuracy']:.2%} | Macro F1 {best['validation_macro_f1']:.4f}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--model", choices=tuple(MODELS), default="bert")
    parser.add_argument("--revision")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--fraction", type=float, choices=(0.25, 0.5, 1.0), default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation_steps) < 1 or not 2 <= args.max_length <= 512:
        parser.error("Use positive epoch, batch and accumulation counts, and max length between 2 and 512.")
    run(args)
