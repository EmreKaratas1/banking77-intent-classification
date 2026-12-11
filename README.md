# Banking77 Intent Classification

An experimental comparison of text classification models for 77 banking customer intents. The project starts with a classical baseline and small neural networks, then extends to pretrained recurrent networks, encoder transformers and parameter-efficient fine-tuning of decoder language models.

**Status:** the validation experiments and held-out evaluation of the six selected models are complete.

## Dataset and evaluation

The [BANKING77 dataset](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) contains 10,003 original training queries and 3,080 original test queries. Four repeated training rows and seven normalized training/test overlaps were removed before a stratified 80/20 split (seed 42).

| Split | Examples | Classes |
|---|---:|---:|
| Training | 7,993 | 77 |
| Validation | 1,999 | 77 |
| Test | 3,080 | 77 |

The original test set is unchanged. Saved file fingerprints ensure that experiments use the same splits. The main metrics are accuracy and macro F1. Training-data fractions of 25%, 50% and 100% are supported.

## Current results

Validation accuracy / macro F1 (single seed 42):

| Model | 25% (1,998) | 50% (3,996) | 100% (7,993) |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 72.94% / 0.6931 | 80.24% / 0.7863 | 85.19% / 0.8482 |
| Embedding + Dense | 68.08% / 0.6671 | 78.24% / 0.7757 | 84.29% / 0.8456 |
| Embedding + CNN | 69.08% / 0.6777 | 78.79% / 0.7868 | 82.24% / 0.8232 |

The nine M0–M2 conditions use nested, stratified training subsets. The CSV also lists the selected full-data validation runs for M3 AWD-LSTM, M4 BERT-base, and M5 Qwen3 LoRA. All twelve conditions use the same validation set. The neural checkpoints were selected by minimum validation loss before held-out evaluation.

See [results/validation_summary.csv](results/validation_summary.csv) for full-precision metrics, run identifiers, timing scope, and device information. CPU pipeline fit times and GPU training times (including epoch validation) are not directly comparable.

To rebuild the three selected full-data rows from local artifacts, pass the run identifiers from the CSV to `09_Code/summarize_validation.py`. For example, in PowerShell:

```powershell
& $p .\09_Code\summarize_validation.py --data-root $course --m3-run $m3Run --m4-run $m4Run --m5-run $m5Run
```

Here `$course` is the local root containing the processed splits and experiment runs. Set `$m3Run`, `$m4Run`, and `$m5Run` to the directory names under `10_Experiments/Runs`. The script verifies the fixed row identities, recomputes accuracy and macro F1, and checks the selected checkpoints before updating the CSV.

## Held-out test results

The six models trained on the full split (seed 42) were evaluated on the original 3,080 test queries, with 40 queries per intent. The table is ordered by test accuracy.

| Model | Accuracy | Macro F1 | Correct / 3,080 |
|---|---:|---:|---:|
| M5 · Qwen3-0.6B LoRA | **91.40%** | **0.9142** | **2,815** |
| M3 · Pretrained AWD-LSTM | 88.31% | 0.8836 | 2,720 |
| M1 · Embedding + Dense | 85.29% | 0.8537 | 2,627 |
| M0 · TF-IDF + Logistic Regression | 84.74% | 0.8455 | 2,610 |
| M2 · Embedding + CNN | 82.92% | 0.8291 | 2,554 |
| M4 · BERT-base | 81.07% | 0.7896 | 2,497 |

M5 achieved 3.08 percentage points higher accuracy than M3. On paired test rows, M5 correctly classified 186 examples that M3 missed, and M3 correctly classified 91 examples that M5 missed. The most frequent directed error for M5 was `top_up_reverted` predicted as `top_up_failed` (6 of 40 examples with the true intent). These results describe the recorded model configurations and seed.

See [results/test_summary.csv](results/test_summary.csv) for full-precision test metrics and run IDs, and [results/test_error_pairs.csv](results/test_error_pairs.csv) for the five most frequent directed errors per model. Evaluation times include model setup. M0 ran on CPU and M1–M5 ran on a GTX 1650 Ti with CUDA.

## Reproduce the baseline

Use Python 3.14.10, the version used for the local experiments. In PowerShell, from the repository root:

```powershell
py -3.14 -m venv .venv
$p = ".\.venv\Scripts\python.exe"
& $p -m pip install -r requirements.txt
& $p .\09_Code\prepare_data.py
& $p .\09_Code\validate_banking77_data.py
& $p .\09_Code\run_baseline.py --fraction 1.0
```

The preparation script downloads the official CSVs and verifies the expected data fingerprints. If the upstream data changes, use `--raw-dir` with the original saved source files. Generated data and experiment artifacts stay outside version control.

For the neural models, install the tested Windows CUDA build separately, on a compatible NVIDIA driver:

```powershell
& $p -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $p .\09_Code\run_neural.py --model M1 --smoke
& $p .\09_Code\run_neural.py --model M1 --fraction 1.0
```

Use `--device cpu` if CUDA is unavailable. The smoke runs are functional checks, not model comparison results. Every full run stores its configuration and validation artifacts under `10_Experiments/Runs`.

## Run the pretrained AWD-LSTM smoke test

After preparing the data and installing the Windows CUDA build above, run:

```powershell
& $p -m pip install --only-binary=:all: fastai==2.8.12 fastdownload==0.0.8 'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128'
& $p -m pip check
& $p .\09_Code\smoke_awd_lstm.py --device cuda
```

The script downloads fastai's WikiText-103 AWD-LSTM weights on first use. It samples two training and one validation example per intent from the fingerprinted splits and builds its vocabulary from the sampled training text. The check trains one epoch with a frozen encoder and one after unfreezing. It verifies finite losses, an encoder parameter update, and output covering all 77 intents.

The run saves `smoke_summary.json` under `10_Experiments/Runs`, including peak PyTorch CUDA memory when run on GPU. This check uses a small sample. Full-data accuracy and macro F1 belong in the main results table after the full experiment.

## Train the pretrained AWD-LSTM on the full training split

```powershell
& $p -u .\09_Code\run_awd_lstm.py --device cuda --fraction 1.0 --batch-size 8
```

M3 uses the fingerprinted training and validation splits and a vocabulary fitted on training text. It trains the head first, then opens the last recurrent layer before fine-tuning the full encoder. The final stage allows up to six epochs and stops after three epochs without a new minimum validation loss. The checkpoint with the lowest validation loss across all stages supplies the reported accuracy and macro F1.

The full-data run assigns 7,993 training rows and validates against all 1,999 validation rows. If the final training batch would contain one row, the loader drops that batch because the classifier uses batch normalization. Each run directory includes configuration, epoch history, the best checkpoint, and row-aligned validation predictions. The test split is reserved for final evaluation.

## Pilot the M4 transformer

From the same environment, install Transformers and run the BERT-base pilot:

```powershell
& $p -m pip install --only-binary=:all: transformers==4.57.6
& $p -m pip check
& $p -u .\09_Code\smoke_transformer.py --device cuda --model bert --steps 12 --batch-size 2 --max-length 64
```

The pilot loads [BERT-base](https://huggingface.co/google-bert/bert-base-uncased) and initializes a fresh 77-class head. It runs a few AdamW steps with dynamically padded batches, checks the validation logits for shape and finite values, and records runtime and peak CUDA memory. The weights are cached locally and the run saves only pilot metrics. If memory or throughput is limiting, repeat the pilot with `--model distilbert`.

## Train the M4 transformer on the full training split

```powershell
& $p -u .\09_Code\run_transformer.py --device cuda --model bert --fraction 1.0 --batch-size 2 --max-length 64 --accumulation-steps 8 --epochs 3
```

M4 uses the same fingerprinted train and validation splits as the other models. The default BERT revision matches the CUDA pilot. It fine-tunes the complete encoder and the new intent head with AdamW and a linearly decaying schedule after warmup. Eight accumulated microbatches of two examples give an effective batch size of 16. The final, smaller group contributes in proportion to its actual sample count.

The runner logs each epoch and saves its lowest-validation-loss checkpoint and the matching validation predictions. The run directory also includes the configuration, epoch history, and final validation metrics. The test split is reserved for final evaluation. If a run is interrupted after a completed epoch, the saved checkpoint and history remain available in that run directory.

## Pilot Qwen3-0.6B with LoRA

Use the same Windows CUDA environment and the Transformers version from M4.

```powershell
& $p -m pip install --only-binary=:all: peft==0.18.1 accelerate==1.12.0
& $p -m pip check
& $p -u .\09_Code\smoke_qwen.py --device cuda --steps 12 --batch-size 1 --max-length 64
```

M5 uses [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) at a pinned revision. The CUDA pilot loads the frozen backbone in FP16 and optimizes FP32 LoRA adapters on the query and value projections and a new 77-class head. It samples two training examples and one validation example per intent. The pilot verifies that the adapter and head update and that the validation logits have the expected shape and finite values.

The first run downloads about 1.2 GB of model weights to the local model cache. The pilot saves `pilot_metrics.json` under `10_Experiments/Runs` with the run settings, step losses, and peak PyTorch CUDA memory. The test split is reserved for final evaluation.

## Train the M5 Qwen3 LoRA classifier on the full training split

```powershell
& $p -u .\09_Code\smoke_qwen.py --device cuda --steps 24 --batch-size 4 --max-length 64
& $p -u .\09_Code\run_qwen.py --device cuda --fraction 1.0 --batch-size 4 --accumulation-steps 4 --max-length 64 --epochs 3
```

The first command checks the proposed batch on the local GPU using the cached model weights. Run full training after the batch check passes. If batch 4 runs out of GPU memory, try batch 2 and eight accumulation steps for the same effective batch of 16.

M5 trains on the same fingerprinted split as M4 and selects the checkpoint with the lowest validation loss. Each run records its configuration, epoch history, aligned validation predictions, class report, and metrics. Each new best epoch saves the LoRA weights and the classification head in an adapter checkpoint. The pinned base weights are loaded from the model cache. The test split is reserved for final evaluation.

## Evaluate the six selected checkpoints

From the repository root, set `$course` to the root containing the processed data and the six local runs identified by `results/validation_summary.csv`. Use the Python environment that trained the checkpoints.

```powershell
& $p .\09_Code\evaluate_test.py --data-root $course --check-only
& $p -u .\09_Code\evaluate_test.py --data-root $course --device cuda
```

The first command checks the run metadata and checkpoint sizes without opening the test split. The second loads the saved checkpoints and evaluates the original 3,080 test examples. It uses the recorded tokenization and label maps, the local BERT tokenizer and configuration, and the pinned Qwen base model from the local cache. It writes a combined test summary, per-model predictions, confusion matrices and class reports, and a checkpoint manifest under `10_Experiments/Final_Test`.

## Dataset attribution

The dataset is provided by PolyAI under [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/LICENSE). The source files are not committed here; the preparation script documents the modifications to the training split.

Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., and Vulić, I. (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/).

The AWD-LSTM smoke test uses the [fastai text learner](https://docs.fast.ai/text/text.learner.html) and the pretrained language model associated with [ULMFiT](https://aclanthology.org/P18-1031/).

This project is developed with AI-assisted programming support. Results, experiment settings and limitations are documented so they can be independently checked.
