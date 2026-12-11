"""Evaluate the six validation-selected BANKING77 runs on the fixed test set."""

import argparse
import csv
import hashlib
import math
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from banking77_data import PROJECT_ROOT, SPLIT_HASHES, SPLIT_SEED, load_split
from run_neural import IntentClassifier, evaluate as evaluate_neural, make_loader as make_neural_loader, save_json
from summarize_validation import read_json, require


MODELS = ("M0", "M1", "M2", "M3", "M4", "M5")


@dataclass(frozen=True)
class SelectedRun:
    model: str
    directory: Path
    config: dict
    checkpoint: Path
    best_epoch: int | None


def preflight(root, label_to_id):
    summary = PROJECT_ROOT / "results" / "validation_summary.csv"
    with summary.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["model"] in MODELS and float(row["train_fraction"]) == 1.0
                and int(row["seed"]) == SPLIT_SEED]
    if sorted(row["model"] for row in rows) != list(MODELS):
        raise ValueError("Expected exactly one audited full-data run per model in validation_summary.csv.")

    runs = []
    for row in sorted(rows, key=lambda item: item["model"]):
        model = row["model"]
        name = row["run_id"]
        if Path(name).name != name or not name.startswith(f"{model}_"):
            raise ValueError(f"Unexpected run ID for {model}: {name}")
        directory = root / "10_Experiments" / "Runs" / name
        config = read_json(directory / "config.json")
        metrics = read_json(directory / "metrics.json")
        expected_experiment = "M0_tfidf_logistic_regression" if model == "M0" else model
        require(config["experiment"] == expected_experiment and not config.get("smoke", False),
                directory, "experiment differs from the selected model")
        require(config["model_seed"] == config["split_seed"] == SPLIT_SEED
                and config["training_fraction"] == 1.0 and config["data_sha256"] == SPLIT_HASHES,
                directory, "the data fingerprint, training fraction or seed changed")
        require(metrics["test_evaluated"] is False, directory, "expected validation-only source metrics")
        require(read_json(directory / "label_map.json") == label_to_id, directory, "label map changed")
        for metric in ("validation_accuracy", "validation_macro_f1"):
            require(math.isclose(float(row[metric]), metrics[metric], rel_tol=0, abs_tol=1e-12),
                    directory, f"{metric} differs from the audited summary")
        best_epoch = int(row["best_epoch"]) if row["best_epoch"] else None
        require(best_epoch == metrics.get("best_epoch"), directory, "selected epoch changed")
        if model == "M5":
            adapter_name = f"adapter_epoch_{best_epoch:02d}"
            require(metrics["adapter_checkpoint"] == adapter_name, directory, "selected adapter changed")
            checkpoint = directory / adapter_name / "adapter_model.safetensors"
            expected_size = metrics["adapter_weight_bytes"]
            adapter = read_json(checkpoint.with_name("adapter_config.json"))
            require(adapter["base_model_name_or_path"] == config["model_id"]
                    and adapter["task_type"] == "SEQ_CLS",
                    directory, "adapter base model or task changed")
        else:
            filename = "model.joblib" if model == "M0" else "best_model.pt"
            checkpoint = directory / filename
            expected_size = metrics["model_bytes"]
        require(checkpoint.is_file() and checkpoint.stat().st_size == expected_size > 0,
                directory, "checkpoint is missing or its size differs from the training record")
        runs.append(SelectedRun(model, directory, config, checkpoint, best_epoch))
        print(f"{model} CHECKPOINT READY | {name} | {checkpoint.name}", flush=True)
    return runs


def neural_predictions(run, frame, label_to_id, device):
    config = run.config
    vocabulary = read_json(run.directory / "vocabulary.json")
    loader, _ = make_neural_loader(frame, label_to_id, vocabulary, config["tokenization"]["max_length"],
                                   config["batch_size"], False, config["model_seed"])
    model = IntentClassifier(run.model, len(vocabulary), len(label_to_id),
                             config["embedding_dim"], config["hidden_dim"], config["dropout"]).to(device)
    model.load_state_dict(torch.load(run.checkpoint, map_location="cpu", weights_only=True))
    loss, targets, predictions = evaluate_neural(model, loader, torch.nn.CrossEntropyLoss(), device)
    expected = frame["category"].map(label_to_id).tolist()
    require(math.isfinite(loss) and targets.tolist() == expected, run.directory,
            "the neural inference outputs are invalid or misaligned")
    return predictions.tolist()


def recurrent_predictions(run, train, frame, labels, label_to_id, root, device):
    from fastai.text.learner import text_classifier_learner
    from fastai.text.models.awdlstm import AWD_LSTM

    from smoke_awd_lstm import make_loaders

    loaders = make_loaders(train, frame, labels, root, device, run.config["batch_size"])
    require(list(loaders.vocab[0]) == read_json(run.directory / "vocabulary.json")
            and list(loaders.vocab[1]) == labels, run.directory, "AWD-LSTM vocabulary changed")
    learner = text_classifier_learner(loaders, AWD_LSTM, pretrained=False, n_out=len(labels))
    learner.model.load_state_dict(torch.load(run.checkpoint, map_location="cpu", weights_only=True))
    with learner.no_bar():
        probabilities, targets = learner.get_preds()
    expected = frame["category"].map(label_to_id).tolist()
    require(targets.tolist() == expected and probabilities.shape == (len(frame), len(labels))
            and torch.isfinite(probabilities).all().item(), run.directory, "AWD-LSTM predictions are invalid or misaligned")
    return probabilities.argmax(dim=1).tolist()


def transformer_predictions(run, frame, labels, label_to_id, root, device):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    from run_transformer import evaluate
    from smoke_transformer import make_loader

    config = run.config
    source = config["model_id"]
    options = {"revision": config["model_revision"], "local_files_only": True,
               "cache_dir": root / "11_Model_Cache" / "huggingface"}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    use_amp = run.model == "M5" and device.type == "cuda"
    if run.model == "M5":
        from peft import PeftModel

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        base = AutoModelForSequenceClassification.from_pretrained(
            source, **options, use_safetensors=True, num_labels=len(labels),
            pad_token_id=tokenizer.pad_token_id, use_cache=False,
            dtype=torch.float16 if use_amp else torch.float32,
            label2id=label_to_id, id2label=dict(enumerate(labels)),
        )
        base.score.float()
        model = PeftModel.from_pretrained(base, run.checkpoint.parent)
    else:
        architecture = AutoConfig.from_pretrained(source, **options, num_labels=len(labels),
                                                  label2id=label_to_id, id2label=dict(enumerate(labels)))
        model = AutoModelForSequenceClassification.from_config(architecture)
        model.load_state_dict(torch.load(run.checkpoint, map_location="cpu", weights_only=True))
    model.to(device)
    loader = make_loader(frame, tokenizer, label_to_id, config["batch_size"], config["max_length"])
    expected = frame["category"].map(label_to_id).tolist()
    with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
        predictions, _ = evaluate(model, loader, expected, device, len(labels))
    return predictions


def predict(run, train, frame, labels, label_to_id, root, device):
    if run.model == "M0":
        with threadpool_limits(limits=2):
            return joblib.load(run.checkpoint).predict(frame["text"]).tolist()
    if run.model in ("M1", "M2"):
        indices = neural_predictions(run, frame, label_to_id, device)
    elif run.model == "M3":
        indices = recurrent_predictions(run, train, frame, labels, label_to_id, root, device)
    else:
        indices = transformer_predictions(run, frame, labels, label_to_id, root, device)
    return [labels[index] for index in indices]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def evaluate_runs(root, runs, train, labels, label_to_id, device):
    frame = load_split("test", root)
    true = frame["category"]
    if set(true) != set(labels):
        raise ValueError("Test labels do not match the training label map.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    parent = root / "10_Experiments" / "Final_Test"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / f"BANKING77_TEST_s{SPLIT_SEED}_{stamp}"
    rows, provenance = [], []
    with TemporaryDirectory(prefix=".banking77-test-", dir=parent) as temporary:
        output = Path(temporary)
        for run in runs:
            device_name = "cpu" if run.model == "M0" else str(device)
            print(f"Evaluating {run.model} | {len(frame):,} held-out rows | {device_name}", flush=True)
            started = perf_counter()
            predicted = predict(run, train, frame, labels, label_to_id, root, device)
            seconds = perf_counter() - started
            require(len(predicted) == len(frame) and set(predicted) <= set(labels),
                    run.directory, "unexpected test prediction count or label")
            accuracy = float(accuracy_score(true, predicted))
            macro_f1 = float(f1_score(true, predicted, labels=labels, average="macro", zero_division=0))
            rows.append({
                "model": run.model, "run_id": run.directory.name, "best_epoch": run.best_epoch,
                "test_examples": len(frame), "test_correct": int((true == predicted).sum()),
                "test_accuracy": accuracy, "test_macro_f1": macro_f1,
                "evaluation_seconds_including_setup": round(seconds, 3), "device": device_name,
            })
            model_dir = output / run.model
            model_dir.mkdir()
            pd.DataFrame({"sample_id": frame["sample_id"], "true_label": true,
                          "predicted_label": predicted}).to_csv(model_dir / "predictions.csv", index=False)
            pd.DataFrame(confusion_matrix(true, predicted, labels=labels),
                         index=pd.Index(labels, name="true_label"), columns=labels).to_csv(model_dir / "confusion_matrix.csv")
            save_json(model_dir / "class_report.json", classification_report(
                true, predicted, labels=labels, output_dict=True, zero_division=0,
            ))
            provenance.append({
                "model": run.model, "run_id": run.directory.name, "best_epoch": run.best_epoch,
                "checkpoint": run.checkpoint.relative_to(run.directory).as_posix(),
                "checkpoint_sha256": digest(run.checkpoint),
                "config_sha256": digest(run.directory / "config.json"),
            })
            print(f"{run.model} TEST | Accuracy {accuracy:.2%} | Macro F1 {macro_f1:.4f} | {seconds:.1f}s", flush=True)
        summary = pd.DataFrame(rows)
        summary["best_epoch"] = summary["best_epoch"].astype("Int64")
        summary.to_csv(output / "test_summary.csv", index=False)
        save_json(output / "manifest.json", {
            "split": "test", "test_sha256": SPLIT_HASHES["test"], "test_examples": len(frame),
            "label_map": label_to_id, "selection": provenance, "python": platform.python_version(),
            "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        })
        output.replace(destination)
    print(f"FINAL TEST COMPLETE | {len(rows)} models | {len(frame):,} examples per model")
    print(f"Results: {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing data, model cache and saved runs.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--check-only", action="store_true", help="Check selected run metadata and checkpoint sizes.")
    args = parser.parse_args()
    root = args.data_root.resolve()
    train = load_split("train", root)
    labels = sorted(train["category"].unique().tolist())
    label_to_id = {label: index for index, label in enumerate(labels)}
    runs = preflight(root, label_to_id)
    if args.check_only:
        print(f"FINAL TEST PREFLIGHT PASSED | {len(runs)} checkpoints", flush=True)
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the PyTorch environment or select --device cpu.")
    torch.set_num_threads(2)
    evaluate_runs(root, runs, train, labels, label_to_id, device)


if __name__ == "__main__":
    main()
