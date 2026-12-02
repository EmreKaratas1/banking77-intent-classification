"""M0: TF-IDF and Logistic Regression (validation only)."""

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from banking77_data import (
    PROJECT_ROOT, SPLIT_HASHES, SPLIT_SEED, load_training_validation,
)


def save_json(path, values):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(values, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def run(root, fraction, seed, threads):
    train, validation, labels = load_training_validation(root, fraction)
    config = {
        "experiment": "M0_tfidf_logistic_regression",
        "training_fraction": fraction,
        "training_samples": len(train),
        "validation_samples": len(validation),
        "number_of_classes": len(labels),
        "split_seed": SPLIT_SEED,
        "model_seed": seed,
        "tfidf": {"max_features": 10000, "ngram_range": [1, 2], "sublinear_tf": True},
        "logistic_regression": {"max_iter": 1000, "random_state": seed},
        "data_sha256": SPLIT_HASHES,
        "evaluation_split": "validation",
        "device": "CPU",
        "thread_limit": threads,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
        },
    }
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
    ])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(root) / "10_Experiments" / "Runs" / f"M0_{int(fraction * 100):03d}pct_s{seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "config.json", config)
    save_json(run_dir / "label_map.json", {label: i for i, label in enumerate(labels)})
    print(f"Training samples: {len(train)} | Validation samples: {len(validation)} | Classes: {len(labels)}", flush=True)
    print("Fitting TF-IDF + Logistic Regression on CPU...", flush=True)

    # Fit both preprocessing and classifier only on the selected training set.
    with threadpool_limits(limits=threads):
        start = perf_counter()
        model.fit(train["text"], train["category"])
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predictions = model.predict(validation["text"])
        prediction_seconds = perf_counter() - start

    accuracy = float(accuracy_score(validation["category"], predictions))
    macro_f1 = float(f1_score(validation["category"], predictions, labels=labels, average="macro", zero_division=0))
    model_path = run_dir / "model.joblib"
    joblib.dump(model, model_path, compress=3)
    metrics = {
        "validation_accuracy": accuracy,
        "validation_macro_f1": macro_f1,
        "pipeline_fit_seconds": fit_seconds,
        "validation_prediction_seconds": prediction_seconds,
        "vocabulary_features": len(model.named_steps["tfidf"].vocabulary_),
        "solver_iterations": model.named_steps["classifier"].n_iter_.tolist(),
        "model_bytes": model_path.stat().st_size,
        "test_evaluated": False,
    }
    save_json(run_dir / "metrics.json", metrics)
    save_json(run_dir / "validation_class_report.json", classification_report(
        validation["category"], predictions, labels=labels, output_dict=True, zero_division=0,
    ))
    pd.DataFrame({
        "sample_id": validation["sample_id"],
        "true_label": validation["category"],
        "predicted_label": predictions,
    }).to_csv(run_dir / "validation_predictions.csv", index=False)
    train[["sample_id", "category"]].to_csv(run_dir / "training_subset.csv", index=False)
    print(f"Validation accuracy: {accuracy:.2%}")
    print(f"Validation macro F1: {macro_f1:.4f}")
    print(f"Pipeline fit time: {fit_seconds:.2f} seconds")
    print(f"Vocabulary features: {metrics['vocabulary_features']}")
    print(f"Saved to: {run_dir}")
    print("Test set evaluated: No")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--fraction", type=float, choices=[0.25, 0.5, 1.0], default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    run(args.project_root.resolve(), args.fraction, args.seed, args.threads)


if __name__ == "__main__":
    main()
