"""Recreate the exact BANKING77 splits used in the experiments."""

import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

from banking77_data import PROJECT_ROOT, SPLIT_HASHES, SPLIT_SEED


SOURCE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
RAW_HASHES = {
    "train": "c13c6d140f3072e184179261fe8204a9094b9fa3b021bcc4ddb3174ee36eea83",
    "test": "e10f6bc95fe4e3eb5e8060f60f09aee8b17d03f23ce0047d9511e8003c26c808",
}


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def read_raw(name, raw_dir):
    if raw_dir is not None:
        data = (raw_dir / f"{name}.csv").read_bytes()
    else:
        with urlopen(SOURCE + f"{name}.csv", timeout=60) as response:
            data = response.read()
    frame = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    digest = hashlib.sha256(csv_bytes(frame)).hexdigest()
    if list(frame.columns) != ["text", "category"] or digest != RAW_HASHES[name]:
        raise ValueError(f"Raw {name} content differs from the experiment snapshot; no files written.")
    return frame


def normalized_text(series):
    return series.str.lower().str.split().str.join(" ")


def prepare(root, raw_dir):
    train_raw = read_raw("train", raw_dir)
    test_raw = read_raw("test", raw_dir)
    clean = train_raw.assign(text_key=normalized_text(train_raw["text"])).drop_duplicates("text_key")
    clean = clean.loc[~clean["text_key"].isin(set(normalized_text(test_raw["text"]))), ["text", "category"]]
    clean = clean.reset_index(drop=True)
    train, val = train_test_split(clean, test_size=0.20, random_state=SPLIT_SEED,
                                  stratify=clean["category"])
    processed = {"train": train, "validation": val, "test": test_raw}
    pending = {root / "04_Data" / "Raw" / f"{name}.csv": csv_bytes(frame)
               for name, frame in (("train", train_raw), ("test", test_raw))}
    for name, frame in processed.items():
        data = csv_bytes(frame)
        if hashlib.sha256(data).hexdigest() != SPLIT_HASHES[name]:
            raise ValueError(f"Unexpected {name} split fingerprint; no files written.")
        pending[root / "04_Data" / "Processed" / f"{name}.csv"] = data
    for path, data in pending.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite different data: {path}")
    for path, data in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
        print(f"Verified: {path.relative_to(root)}")
    print("All five CSV fingerprints match the original experiment files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--raw-dir", type=Path, help="Optional existing directory containing raw train.csv and test.csv.")
    args = parser.parse_args()
    prepare(args.project_root.resolve(), args.raw_dir)
