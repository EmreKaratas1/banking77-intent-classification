"""Verify the selected M3–M5 validation runs and update the portfolio CSV."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from banking77_data import PROJECT_ROOT, SPLIT_HASHES, SPLIT_SEED, load_training_validation


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, run_dir, message):
    if not condition:
        raise ValueError(f"{run_dir.name}: {message}")


def audit_run(model, run_dir, train, validation, labels):
    config = read_json(run_dir / "config.json")
    metrics = read_json(run_dir / "metrics.json")
    label_to_id = {label: index for index, label in enumerate(labels)}
    expected = {
        "experiment": model, "training_fraction": 1.0, "training_samples": len(train),
        "validation_samples": len(validation), "number_of_classes": len(labels),
        "model_seed": SPLIT_SEED, "split_seed": SPLIT_SEED, "data_sha256": SPLIT_HASHES,
    }
    for key, value in expected.items():
        require(config.get(key) == value, run_dir, f"unexpected config field {key}")
    require(metrics.get("test_evaluated") is False, run_dir, "expected validation-only metrics")
    require(read_json(run_dir / "label_map.json") == label_to_id, run_dir, "label map changed")
    recorded_train = pd.read_csv(run_dir / "training_subset.csv", dtype=str, keep_default_na=False)
    require(recorded_train.equals(train[["sample_id", "category"]]), run_dir, "training rows changed")

    predictions = pd.read_csv(run_dir / "validation_predictions.csv", dtype=str, keep_default_na=False)
    expected_rows = validation[["sample_id", "category"]].rename(columns={"category": "true_label"})
    require(predictions[["sample_id", "true_label"]].equals(expected_rows), run_dir,
            "validation IDs or labels changed")
    require(set(predictions["predicted_label"]) <= set(labels), run_dir, "unknown predicted intent")
    accuracy = float(accuracy_score(predictions["true_label"], predictions["predicted_label"]))
    macro_f1 = float(f1_score(predictions["true_label"], predictions["predicted_label"],
                              labels=labels, average="macro", zero_division=0))
    for name, actual in (("validation_accuracy", accuracy), ("validation_macro_f1", macro_f1)):
        require(math.isclose(actual, metrics[name], rel_tol=0, abs_tol=1e-12),
                run_dir, f"{name} differs from saved predictions")

    history = pd.read_csv(run_dir / "history.csv")
    require(len(history) > 0 and len(history) == metrics["epochs_completed"], run_dir, "epoch count changed")
    require(history["epoch"].tolist() == list(range(1, len(history) + 1)), run_dir, "epoch order changed")
    require(history["validation_loss"].map(math.isfinite).all(), run_dir, "non-finite validation loss")
    best = history.loc[history["validation_loss"].idxmin()]
    best_epoch = int(best["epoch"])
    require(best_epoch == metrics["best_epoch"], run_dir, "best epoch differs from minimum validation loss")
    loss_key = "best_validation_loss_during_training" if model == "M3" else "validation_loss"
    require(math.isclose(best["validation_loss"], metrics[loss_key], rel_tol=0, abs_tol=1e-12),
            run_dir, "best loss differs from epoch history")
    if model == "M5":
        adapter_name = f"adapter_epoch_{best_epoch:02d}"
        require(metrics["adapter_checkpoint"] == best["adapter_checkpoint"] == adapter_name,
                run_dir, "selected adapter differs from epoch history")
        checkpoint = run_dir / adapter_name / "adapter_model.safetensors"
        checkpoint_size = metrics["adapter_weight_bytes"]
        require((checkpoint.parent / "adapter_config.json").is_file(), run_dir, "adapter config missing")
    else:
        checkpoint = run_dir / "best_model.pt"
        checkpoint_size = metrics["model_bytes"]
    require(checkpoint.is_file() and checkpoint.stat().st_size == checkpoint_size > 0,
            run_dir, "checkpoint is missing or its size changed")

    seconds = float(metrics["training_seconds_including_epoch_validation"])
    require(math.isfinite(seconds) and seconds > 0, run_dir, "invalid training time")
    return {
        "model": model, "train_fraction": 1.0, "seed": SPLIT_SEED,
        "train_examples": len(train), "validation_examples": len(validation),
        "validation_accuracy": accuracy, "validation_macro_f1": macro_f1,
        "training_seconds": seconds, "timing_scope": "training and epoch validation",
        "device": config["device"], "best_epoch": best_epoch, "epochs_completed": len(history),
        "trainable_parameters": config.get("trainable_parameters"),
        "peak_gpu_allocated_mib": metrics.get("peak_gpu_allocated_mib"),
        "test_evaluated": False, "run_id": run_dir.name,
    }


def update_summary(path, verified):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        original = list(reader)
    if columns != list(verified[0]):
        raise ValueError(f"Unexpected summary columns: {path}")

    def key(row):
        return row["model"], float(row["train_fraction"]), int(row["seed"])

    base_conditions = {(model, portion, SPLIT_SEED) for model in ("M0", "M1", "M2")
                       for portion in (0.25, 0.5, 1.0)}
    row_keys = [key(row) for row in original]
    if len(row_keys) != len(set(row_keys)) or not base_conditions.issubset(row_keys):
        raise ValueError("The existing summary has duplicate rows or missing M0–M2 conditions.")
    replaced = {key(row) for row in verified}
    rows = [row for row in original if key(row) not in replaced] + verified
    rows.sort(key=key)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing 04_Data and 10_Experiments.")
    parser.add_argument("--m3-run", required=True, help="Selected M3 run directory name.")
    parser.add_argument("--m4-run", required=True, help="Selected M4 run directory name.")
    parser.add_argument("--m5-run", required=True, help="Selected M5 run directory name.")
    args = parser.parse_args()
    root = args.data_root.resolve()
    train, validation, labels = load_training_validation(root)
    runs = root / "10_Experiments" / "Runs"
    verified = []
    for model, name in (("M3", args.m3_run), ("M4", args.m4_run), ("M5", args.m5_run)):
        if Path(name).name != name:
            parser.error(f"Give the directory name for {model}.")
        row = audit_run(model, runs / name, train, validation, labels)
        verified.append(row)
        print(f"{model} PASS | Epoch {row['best_epoch']} | "
              f"{row['validation_accuracy']:.2%} accuracy | Macro F1 {row['validation_macro_f1']:.4f}", flush=True)
    summary = PROJECT_ROOT / "results" / "validation_summary.csv"
    update_summary(summary, verified)
    print(f"VALIDATION SUMMARY UPDATED | 3 selected runs verified | {summary}", flush=True)


if __name__ == "__main__":
    main()
