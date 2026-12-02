"""Check the saved BANKING77 splits against the original project data."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["text", "category"]:
            raise ValueError(f"Unexpected CSV columns: {path}: {reader.fieldnames}")
        rows = []
        for line, row in enumerate(reader, start=2):
            text, category = row.get("text"), row.get("category")
            if None in row or not text or not category or not text.strip() or not category.strip():
                raise ValueError(f"Missing or malformed data at {path}:{line}")
            rows.append((text, category))
        return rows


def text_key(text):
    # Use the same normalization as the October notebook.
    return " ".join(text.lower().split())


def summarize(rows):
    counts = Counter(category for _, category in rows)
    keys = [text_key(text) for text, _ in rows]
    return {
        "samples": len(rows),
        "classes": len(counts),
        "normalized_duplicate_rows": len(keys) - len(set(keys)),
        "min_class_size": min(counts.values(), default=0),
        "max_class_size": max(counts.values(), default=0),
    }


def audit(root):
    paths = {
        "raw_train": root / "04_Data" / "Raw" / "train.csv",
        "raw_test": root / "04_Data" / "Raw" / "test.csv",
        "train": root / "04_Data" / "Processed" / "train.csv",
        "validation": root / "04_Data" / "Processed" / "validation.csv",
        "test": root / "04_Data" / "Processed" / "test.csv",
    }
    data = {name: read_rows(path) for name, path in paths.items()}
    stats = {name: summarize(rows) for name, rows in data.items()}
    keys = {name: {text_key(text) for text, _ in rows} for name, rows in data.items()}
    classes = {name: {label for _, label in rows} for name, rows in data.items()}

    # Reconstruct the cleaned pool without changing any of the existing files.
    seen = set()
    unique_train = []
    for text, label in data["raw_train"]:
        key = text_key(text)
        if key not in seen:
            unique_train.append((text, label))
            seen.add(key)
    cleaned = [row for row in unique_train if text_key(row[0]) not in keys["raw_test"]]
    overlap_removed = len(unique_train) - len(cleaned)
    overlaps = {
        "train_validation": len(keys["train"] & keys["validation"]),
        "train_test": len(keys["train"] & keys["test"]),
        "validation_test": len(keys["validation"] & keys["test"]),
    }
    expected_sizes = {"raw_train": 10003, "raw_test": 3080, "train": 7993,
                      "validation": 1999, "test": 3080}
    checks = {
        "expected_sample_counts": all(len(data[name]) == count for name, count in expected_sizes.items()),
        "same_77_classes_in_every_split": len(classes["raw_train"]) == 77
        and all(labels == classes["raw_train"] for labels in classes.values()),
        "raw_training_duplicate_rows": len(data["raw_train"]) - len(unique_train) == 4,
        "removed_raw_train_test_overlap_rows": overlap_removed == 7,
        "cleaned_pool_size": len(cleaned) == 9992,
        "processed_pool_equals_cleaned_raw_pool": Counter(data["train"] + data["validation"]) == Counter(cleaned),
        "no_processed_training_or_validation_duplicates": all(
            stats[name]["normalized_duplicate_rows"] == 0 for name in ("train", "validation")
        ),
        "no_processed_split_overlap": all(count == 0 for count in overlaps.values()),
        "original_test_rows_and_order_preserved": data["test"] == data["raw_test"],
        "one_original_test_duplicate_retained": stats["test"]["normalized_duplicate_rows"] == 1,
    }
    return {
        "audit_time_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "statistics": stats,
        "cleaned_pool_size": len(cleaned),
        "raw_train_test_overlap_rows_removed": overlap_removed,
        "processed_split_overlaps": overlaps,
        "files": {
            name: {
                "path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for name, path in paths.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    result = audit(root)
    for name, summary in result["statistics"].items():
        print(f"{name:12} {summary['samples']:5} samples | {summary['classes']:2} classes"
              f" | duplicates: {summary['normalized_duplicate_rows']}")
    print()
    for name, passed in result["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    output = root / "10_Experiments" / "Summaries"
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    audit_path = output / f"data_audit_{stamp}.json"
    with audit_path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"\nData audit: {result['status']}")
    print(f"Saved to: {audit_path}")
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
