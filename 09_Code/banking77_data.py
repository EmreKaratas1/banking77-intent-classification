"""Common data loading and reproducible training subsets for BANKING77."""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_HASHES = {
    "train": "8a38817626f5013add170a0f0d82a29550ee8360f7b7f8bbde1b261e70d56759",
    "validation": "e6fd53b0fd5551056c0917ac9317f465ef0d76f3ed07acc8cadac58b5cf05254",
    "test": "e10f6bc95fe4e3eb5e8060f60f09aee8b17d03f23ce0047d9511e8003c26c808",
}
SPLIT_SIZES = {"train": 7993, "validation": 1999, "test": 3080}
SPLIT_SEED = 42


def load_split(name, root=PROJECT_ROOT):
    if name not in SPLIT_HASHES:
        raise ValueError(f"Unknown split: {name}")
    path = Path(root) / "04_Data" / "Processed" / f"{name}.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SPLIT_HASHES[name]:
        raise ValueError(f"Data fingerprint changed: {path}")

    frame = pd.read_csv(path, dtype={"text": str, "category": str}, keep_default_na=False)
    if list(frame.columns) != ["text", "category"]:
        raise ValueError(f"Unexpected columns: {path}")
    if len(frame) != SPLIT_SIZES[name] or frame["category"].nunique() != 77:
        raise ValueError(f"Unexpected split size or class count: {path}")

    # Keep original row IDs so predictions can be matched across models.
    frame.insert(0, "sample_id", [f"{name}_{i:05d}" for i in range(len(frame))])
    return frame


def make_training_subset(train, fraction=1.0):
    """Use the same nested and stratified subsets for every model."""
    if fraction not in (0.25, 0.5, 1.0):
        raise ValueError("Training fraction must be 0.25, 0.5 or 1.0")
    if fraction == 1.0:
        return train.copy().reset_index(drop=True)

    half, _ = train_test_split(
        train, train_size=len(train) // 2, random_state=SPLIT_SEED,
        stratify=train["category"],
    )
    if fraction == 0.5:
        return half.reset_index(drop=True)

    quarter, _ = train_test_split(
        half, train_size=len(train) // 4, random_state=SPLIT_SEED,
        stratify=half["category"],
    )
    return quarter.reset_index(drop=True)


def load_training_validation(root=PROJECT_ROOT, fraction=1.0):
    full_train = load_split("train", root)
    validation = load_split("validation", root)
    labels = sorted(full_train["category"].unique().tolist())
    train = make_training_subset(full_train, fraction)
    if set(train["category"]) != set(labels) or set(validation["category"]) != set(labels):
        raise ValueError("The training subset or validation data is missing a class")
    return train, validation, labels
