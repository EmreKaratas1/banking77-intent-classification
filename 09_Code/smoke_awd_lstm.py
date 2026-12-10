"""Check pretrained AWD-LSTM loading and fine-tuning on BANKING77 (M3)."""

import argparse
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import fastai
import pandas as pd
import torch
from fastai.data.block import CategoryBlock, DataBlock
from fastai.data.external import URLs
from fastai.data.transforms import ColReader, ColSplitter
from fastai.text.core import tokenize_df
from fastai.text.data import TextBlock, make_vocab
from fastai.text.learner import text_classifier_learner
from fastai.text.models.awdlstm import AWD_LSTM

from banking77_data import PROJECT_ROOT, SPLIT_HASHES, SPLIT_SEED, load_training_validation
from run_neural import save_json, seed_everything


def make_loaders(train, validation, labels, root, device, batch_size):
    train_tokens, train_counts = tokenize_df(train, "text", n_workers=0)
    valid_tokens, _ = tokenize_df(validation, "text", n_workers=0)
    frame = pd.concat(
        [train_tokens.assign(is_valid=False), valid_tokens.assign(is_valid=True)],
        ignore_index=True,
    )
    block = DataBlock(
        blocks=(TextBlock(None, vocab=make_vocab(train_counts)), CategoryBlock(vocab=labels)),
        get_x=ColReader("text"),
        get_y=ColReader("category"),
        splitter=ColSplitter("is_valid"),
    )
    # Batch normalization in the training head needs at least two examples.
    return block.dataloaders(
        frame, path=root, bs=batch_size, num_workers=0,
        drop_last=len(train) % batch_size == 1, device=device,
    )


def fit_phase(learner, name, lr):
    started = perf_counter()
    with learner.no_bar():
        learner.fit(1, lr=lr)
    train_loss, valid_loss = learner.recorder.values[-1]
    if not (math.isfinite(train_loss) and math.isfinite(valid_loss)):
        raise RuntimeError(f"Non-finite loss during {name}")
    return {
        "phase": name,
        "train_loss": float(train_loss),
        "validation_loss": float(valid_loss),
        "seconds": round(perf_counter() - started, 3),
    }


def run(root, device, batch_size):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check PyTorch or use --device cpu.")

    os.environ.setdefault("FASTAI_HOME", str(root / "11_Model_Cache" / "fastai"))
    seed_everything(SPLIT_SEED)
    torch.set_num_threads(4)
    train, validation, labels = load_training_validation(root)
    train = train.groupby("category").sample(n=2, random_state=SPLIT_SEED)
    validation = validation.groupby("category").sample(n=1, random_state=SPLIT_SEED)
    loaders = make_loaders(train, validation, labels, root, device, batch_size)
    if list(loaders.vocab[1]) != labels:
        raise RuntimeError("Fastai class order differs from the common label order")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Loading pretrained AWD-LSTM on {device}: {URLs.WT103_FWD}", flush=True)
    learner = text_classifier_learner(loaders, AWD_LSTM, pretrained=True, n_out=len(labels))
    encoder_parameter = next(learner.model[0].parameters())
    if encoder_parameter.requires_grad:
        raise RuntimeError("The pretrained encoder is expected to start frozen")

    print("Fitting one epoch with the encoder frozen", flush=True)
    frozen = fit_phase(learner, "frozen_encoder", lr=1e-3)
    learner.unfreeze()
    before_update = encoder_parameter.detach().clone()
    print("Fitting one epoch with the encoder unfrozen", flush=True)
    unfrozen = fit_phase(learner, "unfrozen_encoder", lr=slice(1e-4, 1e-3))
    if torch.equal(before_update, encoder_parameter.detach()):
        raise RuntimeError("No encoder update detected after unfreezing")

    with learner.no_bar():
        probabilities, targets = learner.get_preds()
    if probabilities.shape != (len(loaders.valid_ds), len(labels)):
        raise RuntimeError(f"Unexpected prediction shape: {tuple(probabilities.shape)}")
    if not torch.isfinite(probabilities).all() or sorted(targets.tolist()) != list(range(len(labels))):
        raise RuntimeError("Validation predictions are non-finite or class coverage changed")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = root / "10_Experiments" / "Runs" / f"M3_SMOKE_s{SPLIT_SEED}_{timestamp}"
    run_dir.mkdir(parents=True)
    summary = {
        "status": "passed",
        "model": "M3",
        "smoke_only": True,
        "test_evaluated": False,
        "pretrained_source": URLs.WT103_FWD,
        "seed": SPLIT_SEED,
        "train_sha256": SPLIT_HASHES["train"],
        "validation_sha256": SPLIT_HASHES["validation"],
        "train_examples": len(loaders.train_ds),
        "validation_examples": len(loaders.valid_ds),
        "prediction_shape": list(probabilities.shape),
        "encoder_updated": True,
        "batch_size": batch_size,
        "fastai": fastai.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "phases": [frozen, unfrozen],
    }
    if device.type == "cuda":
        summary["gpu"] = torch.cuda.get_device_name(device)
        summary["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
        summary["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 2**20, 2)
        print(f"Peak PyTorch CUDA memory: {summary['peak_allocated_mib']} MiB allocated, "
              f"{summary['peak_reserved_mib']} MiB reserved")

    save_json(run_dir / "smoke_summary.json", summary)
    print(f"M3 SMOKE TEST PASSED | {tuple(probabilities.shape)} | {run_dir.relative_to(root)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, choices=(4, 8, 16), default=8)
    args = parser.parse_args()
    run(args.project_root.resolve(), torch.device(args.device), args.batch_size)
