"""Train and validate the pretrained AWD-LSTM classifier (M3)."""

import argparse
import math
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import fastai
import pandas as pd
import torch
from fastai.callback.core import Callback, CancelFitException
from fastai.data.external import URLs
from fastai.metrics import F1Score, accuracy
from fastai.text.learner import text_classifier_learner
from fastai.text.models.awdlstm import AWD_LSTM
from sklearn.metrics import accuracy_score, classification_report, f1_score

from banking77_data import PROJECT_ROOT, SPLIT_HASHES, SPLIT_SEED, load_training_validation
from run_neural import save_json, seed_everything
from smoke_awd_lstm import make_loaders


def cuda_memory(device):
    if device.type != "cuda":
        return {"peak_gpu_allocated_mib": None, "peak_gpu_reserved_mib": None}
    return {
        "peak_gpu_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
        "peak_gpu_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2),
    }


class ExperimentRecorder(Callback):
    """Track validation-loss checkpoints across all fine-tuning stages."""

    order = 60

    def __init__(self, run_dir, device, patience):
        self.run_dir = run_dir
        self.device = device
        self.patience = patience
        self.history = []
        self.best_loss = math.inf
        self.best_epoch = 0
        self.checkpoint = run_dir / "best_model.pt"

    def before_fit(self):
        self.stale_epochs = 0

    def before_epoch(self):
        self.epoch_started = perf_counter()

    def after_epoch(self):
        train_loss, valid_loss, valid_accuracy, valid_f1 = map(float, self.recorder.values[-1])
        if not all(map(math.isfinite, (train_loss, valid_loss, valid_accuracy, valid_f1))):
            raise RuntimeError("Non-finite statistics during AWD-LSTM training")
        epoch = len(self.history) + 1
        improved = valid_loss < self.best_loss
        if improved:
            pending = self.checkpoint.with_suffix(".tmp")
            torch.save(self.model.state_dict(), pending)
            pending.replace(self.checkpoint)
            self.best_epoch = epoch
            self.best_loss = valid_loss
        self.stale_epochs = 0 if improved else self.stale_epochs + 1
        record = {
            "epoch": epoch, "stage": self.stage, "train_smoothed_loss": train_loss,
            "validation_loss": valid_loss, "validation_accuracy": valid_accuracy,
            "validation_macro_f1": valid_f1, "epoch_seconds": perf_counter() - self.epoch_started,
            **cuda_memory(self.device),
        }
        self.history.append(record)
        pd.DataFrame(self.history).to_csv(self.run_dir / "history.csv", index=False)
        print(f"Epoch {epoch:02d} | {self.stage} | val loss {valid_loss:.4f} | "
              f"val acc {valid_accuracy:.2%} | val F1 {valid_f1:.4f} | "
              f"{record['epoch_seconds']:.1f}s | CUDA peak {record['peak_gpu_allocated_mib']} MiB"
              f"{' | saved best' if improved else ''}", flush=True)
        if self.stage == "unfrozen" and self.stale_epochs >= self.patience:
            print(f"Early stopping after {epoch} epochs.", flush=True)
            raise CancelFitException


def run(args):
    root = args.project_root.resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check PyTorch or use --device cpu.")
    os.environ.setdefault("FASTAI_HOME", str(root / "11_Model_Cache" / "fastai"))
    seed_everything(args.seed)
    torch.set_num_threads(4)
    train, validation, labels = load_training_validation(root, args.fraction)
    class_ids = list(range(len(labels)))
    loaders = make_loaders(train, validation, labels, root, device, args.batch_size)
    if list(loaders.vocab[1]) != labels:
        raise RuntimeError("Fastai class order differs from the common label order")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = root / "10_Experiments" / "Runs" / (
        f"M3_{int(args.fraction * 100):03d}pct_s{args.seed}_{stamp}"
    )
    run_dir.mkdir(parents=True)
    stages = [
        ("frozen", -1, 1, 1e-3, 1e-3),
        ("last_recurrent_layer", -2, 1, 1e-4, 1e-3),
        ("unfrozen", 0, args.unfrozen_epochs, 1e-4, 1e-3),
    ]
    save_json(run_dir / "config.json", {
        "experiment": "M3", "training_fraction": args.fraction,
        "training_samples": len(train), "validation_samples": len(validation),
        "number_of_classes": len(labels), "drop_singleton_training_batch": loaders.train.drop_last,
        "batch_size": args.batch_size, "model_seed": args.seed, "split_seed": SPLIT_SEED,
        "data_sha256": SPLIT_HASHES, "pretrained_source": URLs.WT103_FWD,
        "checkpoint_selection": "minimum validation loss across all stages",
        "unfrozen_patience": args.patience, "optimizer": "fastai Adam", "precision": "float32",
        "stages": [
            {"stage": name, "freeze_to": groups, "epochs": epochs, "lr_min": low, "lr_max": high}
            for name, groups, epochs, low, high in stages
        ],
        "device": str(device),
        "environment": {
            "python": platform.python_version(), "fastai": fastai.__version__,
            "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    })
    label_to_id = dict(zip(labels, class_ids))
    save_json(run_dir / "label_map.json", label_to_id)
    save_json(run_dir / "vocabulary.json", list(loaders.vocab[0]))
    train[["sample_id", "category"]].to_csv(run_dir / "training_subset.csv", index=False)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tracker = ExperimentRecorder(run_dir, device, args.patience)
    learner = text_classifier_learner(
        loaders, AWD_LSTM, pretrained=True, n_out=len(labels),
        metrics=[accuracy, F1Score(average="macro", labels=class_ids)],
    )
    print(f"M3 | {device} | Train {len(train):,} | Validation {len(validation):,} | "
          f"Classes {len(labels)} | Batch {args.batch_size} | {run_dir}", flush=True)
    started = perf_counter()
    with learner.no_bar(), learner.no_logging():
        for name, groups, epochs, lr_min, lr_max in stages:
            tracker.stage = name
            learner.freeze_to(groups)
            lr = lr_max if lr_min == lr_max else slice(lr_min, lr_max)
            learner.fit(epochs, lr=lr, cbs=tracker)
    if device.type == "cuda":
        torch.cuda.synchronize()
    fit_seconds = perf_counter() - started
    memory = cuda_memory(device)

    learner.model.load_state_dict(torch.load(tracker.checkpoint, map_location="cpu", weights_only=True))
    with learner.no_bar():
        probabilities, targets, losses = learner.get_preds(with_loss=True)
    expected_targets = validation["category"].map(label_to_id).tolist()
    if targets.tolist() != expected_targets or probabilities.shape != (len(validation), len(labels)):
        raise RuntimeError("Validation predictions do not align with the fixed validation rows")
    if not torch.isfinite(probabilities).all() or not torch.isfinite(losses).all():
        raise RuntimeError("Non-finite values in final validation")
    predictions = probabilities.argmax(dim=1).tolist()
    val_accuracy = float(accuracy_score(expected_targets, predictions))
    val_f1 = float(f1_score(expected_targets, predictions, labels=class_ids, average="macro", zero_division=0))
    pd.DataFrame({
        "sample_id": validation["sample_id"], "true_label": validation["category"],
        "predicted_label": [labels[index] for index in predictions],
    }).to_csv(run_dir / "validation_predictions.csv", index=False)
    save_json(run_dir / "validation_class_report.json", classification_report(
        expected_targets, predictions, labels=class_ids, target_names=labels,
        zero_division=0, output_dict=True,
    ))
    save_json(run_dir / "metrics.json", {
        "validation_accuracy": val_accuracy, "validation_macro_f1": val_f1,
        "validation_loss": losses.mean().item(), "best_epoch": tracker.best_epoch,
        "best_validation_loss_during_training": tracker.best_loss,
        "epochs_completed": len(tracker.history),
        "training_seconds_including_epoch_validation": fit_seconds,
        "model_bytes": tracker.checkpoint.stat().st_size, "test_evaluated": False, **memory,
    })
    print(f"M3 COMPLETE | Best epoch {tracker.best_epoch} | Validation accuracy {val_accuracy:.2%} | "
          f"Macro F1 {val_f1:.4f} | {fit_seconds:.1f}s", flush=True)
    print(f"Results: {run_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--fraction", type=float, choices=(0.25, 0.5, 1.0), default=1.0)
    parser.add_argument("--batch-size", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--unfrozen-epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    if min(args.unfrozen_epochs, args.patience) < 1:
        parser.error("--unfrozen-epochs and --patience must be positive")
    run(args)
