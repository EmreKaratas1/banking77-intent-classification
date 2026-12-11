"""Train and validate the M5 Qwen3 LoRA classifier on the fixed BANKING77 splits."""

import argparse
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd
import peft
import torch
import transformers
from sklearn.metrics import classification_report
from transformers import get_linear_schedule_with_warmup

from banking77_data import PROJECT_ROOT, SPLIT_HASHES, SPLIT_SEED, load_training_validation
from run_neural import save_json, seed_everything
from run_transformer import evaluate, train_epoch
from smoke_qwen import LEARNING_RATE, LORA_ALPHA, LORA_RANK, LORA_TARGETS, MODEL_ID, MODEL_REVISION, load_lora_classifier
from smoke_transformer import make_loader


def run(args):
    root = args.project_root.resolve()
    device = torch.device(args.device)
    on_cuda = device.type == "cuda"
    if on_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; verify the PyTorch installation.")
    seed_everything(args.seed)
    torch.set_num_threads(2)
    train, validation, labels = load_training_validation(root, args.fraction)
    label_to_id = {label: index for index, label in enumerate(labels)}
    expected_labels = validation["category"].map(label_to_id).tolist()

    print(f"M5 | {device} | loading {MODEL_ID} at {MODEL_REVISION}", flush=True)
    tokenizer, model, base_dtype = load_lora_classifier(root, labels, device)
    training = make_loader(train, tokenizer, label_to_id, args.batch_size, args.max_length, shuffle=True)
    evaluation = make_loader(validation, tokenizer, label_to_id, args.batch_size, args.max_length)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable_count = sum(parameter.numel() for parameter in trainable)
    total_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.01, foreach=False)
    scaler = torch.amp.GradScaler(device.type, enabled=on_cuda, init_scale=128)
    updates_per_epoch = math.ceil(len(training) / args.accumulation_steps)
    total_updates = updates_per_epoch * args.epochs
    warmup_updates = total_updates // 10
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_updates, total_updates)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = root / "10_Experiments" / "Runs" / (
        f"M5_qwen3_06b_{int(args.fraction * 100):03d}pct_s{args.seed}_{timestamp}"
    )
    run_dir.mkdir(parents=True)
    effective_batch = args.batch_size * args.accumulation_steps
    save_json(run_dir / "config.json", {
        "experiment": "M5", "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "training_fraction": args.fraction, "training_samples": len(train),
        "validation_samples": len(validation), "number_of_classes": len(labels),
        "batch_size": args.batch_size, "max_length": args.max_length,
        "accumulation_steps": args.accumulation_steps, "effective_batch_size": effective_batch,
        "learning_rate": LEARNING_RATE, "optimizer": "AdamW", "weight_decay": 0.01,
        "schedule": "linear with warmup", "warmup_updates": warmup_updates,
        "planned_optimizer_updates": total_updates, "epochs": args.epochs,
        "base_dtype": str(base_dtype), "trainable_dtype": str(torch.float32),
        "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "lora_targets": list(LORA_TARGETS),
        "trainable_parameters": trainable_count, "total_parameters": total_count,
        "model_seed": args.seed, "split_seed": SPLIT_SEED, "data_sha256": SPLIT_HASHES,
        "checkpoint_selection": "minimum validation loss", "device": str(device),
        "environment": {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "transformers": transformers.__version__, "peft": peft.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if on_cuda else None,
        },
    })
    save_json(run_dir / "label_map.json", label_to_id)
    train[["sample_id", "category"]].to_csv(run_dir / "training_subset.csv", index=False)
    print(f"Train {len(train):,} | Validation {len(validation):,} | Classes {len(labels)} | "
          f"{args.epochs} epochs | effective batch {effective_batch}")
    print(f"Trainable parameters | {trainable_count:,} / {total_count:,}")
    print(f"Results: {run_dir}", flush=True)

    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    history = []
    best = {"validation_loss": math.inf}
    best_predictions = []
    for epoch in range(1, args.epochs + 1):
        epoch_started = perf_counter()
        train_loss, updates = train_epoch(
            model, training, optimizer, scheduler, device, args.accumulation_steps, epoch, scaler=scaler,
        )
        if updates == 0:
            raise RuntimeError(f"No optimizer updates completed in epoch {epoch}.")
        with torch.autocast(device.type, dtype=base_dtype, enabled=on_cuda):
            predictions, scores = evaluate(model, evaluation, expected_labels, device, len(labels))
        epoch_seconds = perf_counter() - epoch_started
        adapter_name = None
        if scores["validation_loss"] < best["validation_loss"]:
            adapter_name = f"adapter_epoch_{epoch:02d}"
            temporary = run_dir / f".{adapter_name}.tmp"
            model.save_pretrained(temporary, safe_serialization=True, save_embedding_layers=False)
            temporary.replace(run_dir / adapter_name)
            best = scores | {"best_epoch": epoch, "adapter_checkpoint": adapter_name}
            best_predictions = predictions
        history.append({
            "epoch": epoch, "training_loss": train_loss, "optimizer_updates": updates,
            "skipped_optimizer_updates": updates_per_epoch - updates,
            **scores, "epoch_seconds": epoch_seconds, "adapter_checkpoint": adapter_name,
        })
        temporary_history = run_dir / "history.tmp"
        pd.DataFrame(history).to_csv(temporary_history, index=False)
        temporary_history.replace(run_dir / "history.csv")
        print(f"Epoch {epoch:02d} | val loss {scores['validation_loss']:.4f} | "
              f"val acc {scores['validation_accuracy']:.2%} | val F1 {scores['validation_macro_f1']:.4f} | "
              f"{epoch_seconds:.1f}s", flush=True)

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
    if on_cuda:
        memory = {
            "peak_gpu_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
            "peak_gpu_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2),
        }
        print(f"CUDA peak | {memory['peak_gpu_allocated_mib']:.2f} MiB allocated | "
              f"{memory['peak_gpu_reserved_mib']:.2f} MiB reserved")
    adapter_weights = run_dir / best["adapter_checkpoint"] / "adapter_model.safetensors"
    save_json(run_dir / "metrics.json", {
        **best, "epochs_completed": len(history),
        "training_seconds_including_epoch_validation": training_seconds,
        "adapter_weight_bytes": adapter_weights.stat().st_size, "test_evaluated": False, **memory,
    })
    print(f"M5 COMPLETE | Best epoch {best['best_epoch']} | "
          f"Validation accuracy {best['validation_accuracy']:.2%} | Macro F1 {best['validation_macro_f1']:.4f}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--fraction", type=float, choices=(0.25, 0.5, 1.0), default=1.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation_steps) < 1 or not 2 <= args.max_length <= 512:
        parser.error("Use positive epoch, batch and accumulation counts, and max length between 2 and 512.")
    run(args)
