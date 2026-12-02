"""M1: Embedding + Dense; M2: Embedding + 1D CNN. Validation only."""

import argparse
import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from banking77_data import PROJECT_ROOT, SPLIT_HASHES, SPLIT_SEED, load_training_validation
from banking77_text import PAD_ID, TOKEN_PATTERN, encode_texts, fit_vocabulary


class IntentClassifier(nn.Module):
    def __init__(self, architecture, vocab_size, num_classes, embedding_dim=64,
                 hidden_dim=128, dropout=0.3):
        super().__init__()
        self.architecture = architecture
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        if architecture == "M2":
            self.convolution = nn.Conv1d(embedding_dim, hidden_dim, kernel_size=3, padding=1)
            pooled_dim = hidden_dim
        else:
            pooled_dim = embedding_dim
        self.classifier = nn.Sequential(nn.Linear(pooled_dim, hidden_dim), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))

    def forward(self, ids):
        mask = ids.ne(PAD_ID)
        embedded = self.embedding(ids)
        if self.architecture == "M2":
            features = torch.relu(self.convolution(embedded.transpose(1, 2)))
            # Exclude padded positions from global max pooling.
            features = features.masked_fill(~mask.unsqueeze(1), float("-inf"))
            pooled = features.max(dim=2).values
        else:
            # Average over actual words only, ignoring zero padding.
            weights = mask.unsqueeze(-1).to(embedded.dtype)
            pooled = (embedded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return self.classifier(pooled)


def save_json(path, values):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(values, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(frame, label_to_id, vocabulary, max_length, batch_size, shuffle, seed):
    features, stats = encode_texts(frame["text"].tolist(), vocabulary, max_length)
    # Explicit copy keeps the NumPy buffer writable under pandas Copy-on-Write.
    targets = frame["category"].map(label_to_id).to_numpy(dtype=np.int64, copy=True)
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(targets))
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                        num_workers=0, generator=generator)
    return loader, stats


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_pred, all_true = [], []
    with torch.inference_mode():
        for ids, target in loader:
            ids, target = ids.to(device), target.to(device)
            logits = model(ids)
            total_loss += criterion(logits, target).item() * target.numel()
            all_pred.extend(logits.argmax(dim=1).cpu().tolist())
            all_true.extend(target.cpu().tolist())
    return total_loss / len(all_true), np.asarray(all_true), np.asarray(all_pred)


def run(args):
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check PyTorch or choose --device cpu.")
    device = torch.device(args.device)
    train, validation, labels = load_training_validation(args.project_root, args.fraction)
    label_to_id = {label: i for i, label in enumerate(labels)}
    if args.smoke:
        # A short functional check, not a result for the experiment table.
        train = train.iloc[:128].copy()
        validation = validation.iloc[:128].copy()
    vocabulary = fit_vocabulary(train["text"], args.max_features)
    train_loader, train_stats = make_loader(train, label_to_id, vocabulary, args.max_length,
                                           args.batch_size, True, args.seed)
    val_loader, val_stats = make_loader(validation, label_to_id, vocabulary, args.max_length,
                                       args.batch_size, False, args.seed)
    model = IntentClassifier(args.model, len(vocabulary), len(labels), args.embedding_dim,
                             args.hidden_dim, args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    epochs = 1 if args.smoke else args.epochs
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    prefix = "SMOKE_" if args.smoke else ""
    run_dir = args.project_root / "10_Experiments" / "Runs" / f"{prefix}{args.model}_{int(args.fraction*100):03d}pct_s{args.seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {"experiment": args.model, "smoke": args.smoke,
              "training_fraction": args.fraction, "training_samples": len(train),
              "validation_samples": len(validation), "number_of_classes": len(labels),
              "split_seed": SPLIT_SEED, "model_seed": args.seed,
              "tokenization": {"pattern": TOKEN_PATTERN, "lowercase": True, "padding": "post",
                               "truncation": "post", "max_length": args.max_length,
                               "max_features_including_special_tokens": args.max_features,
                               "vocab_size": len(vocabulary)},
              "embedding_dim": args.embedding_dim, "hidden_dim": args.hidden_dim,
              "dropout": args.dropout, "batch_size": args.batch_size, "max_epochs": epochs,
              "optimizer": "Adam", "learning_rate": args.learning_rate,
              "loss": "cross_entropy", "checkpoint_selection": "minimum validation loss",
              "patience": args.patience, "precision": "float32", "trainable_parameters": parameters,
              "data_sha256": SPLIT_HASHES, "train_token_statistics": train_stats,
              "validation_token_statistics": val_stats, "evaluation_split": "validation",
              "device": str(device), "environment": {"python": platform.python_version(),
              "platform": platform.platform(), "torch": str(torch.__version__),
              "cuda_runtime": torch.version.cuda, "numpy": np.__version__,
              "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}}
    save_json(run_dir / "config.json", config)
    save_json(run_dir / "label_map.json", label_to_id)
    save_json(run_dir / "vocabulary.json", vocabulary)
    train[["sample_id", "category"]].to_csv(run_dir / "training_subset.csv", index=False)
    print(f"{args.model} | {'SMOKE TEST' if args.smoke else 'FULL EXPERIMENT'} | Device: {device}", flush=True)
    print(f"Train: {len(train)} | Validation: {len(validation)} | Classes: {len(labels)}", flush=True)
    print(f"Vocabulary: {len(vocabulary)} | Trainable parameters: {parameters:,}", flush=True)
    print(f"Train/validation truncated: {train_stats['truncated_examples']}/{val_stats['truncated_examples']}", flush=True)
    print(f"Outputs: {run_dir}", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    start = perf_counter()
    history = []
    best_loss, best_epoch, stale = float("inf"), 0, 0
    checkpoint = run_dir / "best_model.pt"
    for epoch in range(1, epochs + 1):
        epoch_start = perf_counter()
        model.train()
        train_loss = correct = seen = 0
        for ids, target in train_loader:
            ids, target = ids.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(ids)
            loss = criterion(logits, target)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * target.numel()
            correct += (logits.argmax(dim=1) == target).sum().item()
            seen += target.numel()
        val_loss, true, pred = evaluate(model, val_loader, criterion, device)
        if not np.isfinite(val_loss):
            raise RuntimeError("Non-finite validation loss")
        val_accuracy = float(accuracy_score(true, pred))
        val_f1 = float(f1_score(true, pred, labels=list(range(len(labels))), average="macro", zero_division=0))
        improved = val_loss < best_loss
        if improved:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
        record = {"epoch": epoch, "train_loss": train_loss / seen,
                  "train_accuracy": correct / seen, "validation_loss": val_loss,
                  "validation_accuracy": val_accuracy, "validation_macro_f1": val_f1,
                  "epoch_seconds": perf_counter() - epoch_start}
        history.append(record)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"Epoch {epoch:02d}/{epochs:02d} | train loss {record['train_loss']:.4f} | "
              f"val loss {val_loss:.4f} | val acc {val_accuracy:.2%} | "
              f"val F1 {val_f1:.4f} | {record['epoch_seconds']:.1f}s"
              f"{' | saved best' if improved else ''}", flush=True)
        if stale >= args.patience:
            print(f"Early stopping after {epoch} epochs.", flush=True)
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    fit_seconds = perf_counter() - start
    # Report the checkpoint chosen using validation loss, not the last epoch.
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    begin = perf_counter()
    validation_loss, true, pred = evaluate(model, val_loader, criterion, device)
    prediction_seconds = perf_counter() - begin
    accuracy = float(accuracy_score(true, pred))
    macro_f1 = float(f1_score(true, pred, labels=list(range(len(labels))), average="macro", zero_division=0))
    metrics = {"validation_accuracy": accuracy, "validation_macro_f1": macro_f1,
               "validation_loss": validation_loss, "best_epoch": best_epoch,
               "best_validation_loss_during_training": best_loss,
               "highest_validation_accuracy_during_training": max(h["validation_accuracy"] for h in history),
               "epochs_completed": len(history), "training_seconds_including_epoch_validation": fit_seconds,
               "validation_prediction_seconds": prediction_seconds, "trainable_parameters": parameters,
               "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
               "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else None,
               "model_bytes": checkpoint.stat().st_size, "test_evaluated": False, "smoke": args.smoke}
    save_json(run_dir / "metrics.json", metrics)
    save_json(run_dir / "validation_class_report.json", classification_report(
        true, pred, labels=list(range(len(labels))), target_names=labels,
        zero_division=0, output_dict=True))
    pd.DataFrame({"sample_id": validation["sample_id"], "true_label": [labels[i] for i in true],
                  "predicted_label": [labels[i] for i in pred]}).to_csv(run_dir / "validation_predictions.csv", index=False)
    print(f"Best epoch by validation loss: {best_epoch}")
    print(f"Validation accuracy: {accuracy:.2%}")
    print(f"Validation macro F1: {macro_f1:.4f}")
    print(f"Training time: {fit_seconds:.2f} seconds")
    print(f"Peak allocated GPU memory (MiB): {metrics['peak_gpu_allocated_mib']}")
    print(f"Saved to: {run_dir}")
    print("Test set evaluated: No")
    if args.smoke:
        print("SMOKE TEST PASSED (not a comparable model result)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--model", choices=("M1", "M2"), default="M1")
    parser.add_argument("--fraction", type=float, choices=(0.25, 0.5, 1.0), default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-features", type=int, default=10000)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    if min(args.threads, args.max_length, args.embedding_dim, args.hidden_dim,
           args.batch_size, args.epochs, args.patience) < 1 or args.max_features < 2:
        parser.error("Sizes, epochs, patience and threads must be positive (vocabulary >=2)")
    if not 0 <= args.dropout < 1 or args.learning_rate <= 0:
        parser.error("Invalid dropout or learning rate")
    run(args)


if __name__ == "__main__":
    main()
