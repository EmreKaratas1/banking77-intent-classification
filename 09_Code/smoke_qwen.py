"""Check Qwen3 LoRA updates and CUDA memory on small BANKING77 samples."""

import argparse
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from time import perf_counter

import peft
import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from banking77_data import PROJECT_ROOT, SPLIT_SEED, load_training_validation
from run_neural import save_json, seed_everything
from smoke_transformer import make_loader


MODEL_ID = "Qwen/Qwen3-0.6B-Base"
MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
LEARNING_RATE = 2e-4
LORA_RANK = 8
LORA_ALPHA = 16
LORA_TARGETS = ("q_proj", "v_proj")


def load_lora_classifier(root, labels, device):
    cache_dir = root / "11_Model_Cache" / "huggingface"
    model_options = {"revision": MODEL_REVISION, "cache_dir": cache_dir}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **model_options)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_dtype = torch.float16 if device.type == "cuda" else torch.float32
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, **model_options, use_safetensors=True, dtype=base_dtype,
        num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={label: index for index, label in enumerate(labels)},
        pad_token_id=tokenizer.pad_token_id, use_cache=False,
    )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=list(LORA_TARGETS), modules_to_save=["score"],
    )
    model = get_peft_model(base_model, lora_config).to(device)
    # AdamW and gradient scaling use FP32 adapter and head parameters.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return tokenizer, model, base_dtype


def run(args):
    root = args.project_root.resolve()
    device = torch.device(args.device)
    on_cuda = device.type == "cuda"
    if on_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; verify the PyTorch installation.")
    seed_everything(SPLIT_SEED)
    torch.set_num_threads(2)
    train, validation, labels = load_training_validation(root)
    train = train.groupby("category").sample(n=2, random_state=SPLIT_SEED)
    validation = validation.groupby("category").sample(n=1, random_state=SPLIT_SEED)
    label_to_id = {label: index for index, label in enumerate(labels)}

    print(f"M5 | {device} | loading {MODEL_ID} at {MODEL_REVISION}", flush=True)
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    tokenizer, model, base_dtype = load_lora_classifier(root, labels, device)
    training = make_loader(train, tokenizer, label_to_id, args.batch_size, args.max_length, longest_first=True)
    evaluation = make_loader(validation, tokenizer, label_to_id, args.batch_size, args.max_length)
    if args.steps > len(training):
        raise ValueError(f"Only {len(training)} training batches are available in this pilot.")

    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if any("lora_" not in name and "score.modules_to_save." not in name for name in trainable):
        raise RuntimeError("A parameter outside the LoRA adapters and classification head is trainable.")
    probe_names = [
        next((name for name in trainable if marker in name), None)
        for marker in ("lora_B.", "score.modules_to_save.")
    ]
    if None in probe_names:
        raise RuntimeError("Expected both a trainable LoRA adapter and a trainable classification head.")
    before = {name: trainable[name].detach().clone() for name in probe_names}
    trainable_count = sum(parameter.numel() for parameter in trainable.values())
    total_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Trainable parameters | {trainable_count:,} / {total_count:,}", flush=True)

    optimizer = torch.optim.AdamW(trainable.values(), lr=LEARNING_RATE, foreach=False)
    scaler = torch.amp.GradScaler(device.type, enabled=on_cuda, init_scale=128)
    model.train()
    loss_values = []
    started = perf_counter()
    for step, batch in enumerate(islice(training, args.steps), start=1):
        optimizer.zero_grad(set_to_none=True)
        inputs = {key: value.to(device) for key, value in batch.items()}
        with torch.autocast(device.type, dtype=base_dtype, enabled=on_cuda):
            loss = model(**inputs).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}.")
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale_before:
            raise RuntimeError(f"FP16 gradient overflow skipped the optimizer update at step {step}.")
        loss_values.append(loss.item())
        print(f"Step {step:02d}/{args.steps:02d} | loss {loss_values[-1]:.4f}", flush=True)
    training_seconds = perf_counter() - started
    for name, original in before.items():
        updated = trainable[name].detach()
        if not torch.isfinite(updated).all() or torch.equal(updated, original):
            raise RuntimeError(f"Expected a finite parameter update for {name}.")

    model.eval()
    with torch.inference_mode(), torch.autocast(device.type, dtype=base_dtype, enabled=on_cuda):
        logits = torch.cat([
            model(**{key: value.to(device) for key, value in batch.items() if key != "labels"}).logits.cpu()
            for batch in evaluation
        ])
    if logits.shape != (len(validation), len(labels)) or not torch.isfinite(logits).all():
        raise RuntimeError("Unexpected validation logit shape or non-finite validation logits.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = root / "10_Experiments" / "Runs" / f"M5_PILOT_qwen3_06b_s{SPLIT_SEED}_{timestamp}"
    run_dir.mkdir(parents=True)
    metrics = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "seed": SPLIT_SEED, "pilot_only": True, "test_evaluated": False,
        "device": str(device), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "peft": peft.__version__,
        "base_dtype": str(base_dtype), "trainable_dtype": str(torch.float32),
        "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "lora_targets": list(LORA_TARGETS),
        "trainable_parameters": trainable_count, "total_parameters": total_count,
        "batch_size": args.batch_size, "max_length": args.max_length, "learning_rate": LEARNING_RATE,
        "steps": args.steps, "training_losses": loss_values, "training_seconds": training_seconds,
        "validation_shape": list(logits.shape), "adapter_updated": True, "classification_head_updated": True,
    }
    if on_cuda:
        metrics["gpu"] = torch.cuda.get_device_name(device)
        metrics["peak_gpu_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
        metrics["peak_gpu_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 2**20, 2)
        print(f"CUDA peak | {metrics['peak_gpu_allocated_mib']:.2f} MiB allocated | "
              f"{metrics['peak_gpu_reserved_mib']:.2f} MiB reserved")
    save_json(run_dir / "pilot_metrics.json", metrics)
    print(f"M5 PILOT PASSED | {args.steps} steps in {training_seconds:.2f}s | "
          f"validation shape {tuple(logits.shape)}")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1 or not 2 <= args.max_length <= 512:
        parser.error("Use positive steps and batch size, and a max length between 2 and 512.")
    run(args)
