# Banking77 Intent Classification

An experimental comparison of text classification models for 77 banking customer intents. The project starts with a classical baseline and small neural networks, then extends to pretrained recurrent networks, encoder transformers and parameter-efficient fine-tuning of decoder language models.

**Status:** work in progress. Only verified validation results are listed. The test set is reserved for final evaluation after model selection.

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

All nine conditions use the same validation set and nested, stratified training subsets. Neural checkpoints are selected by minimum validation loss, with up to 20 epochs and early stopping. The test set has not been evaluated.

See [results/validation_summary.csv](results/validation_summary.csv) for full-precision metrics, run identifiers, timing scope, and device information. CPU pipeline fit times and GPU training times (including epoch validation) are not directly comparable.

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

## Dataset attribution

The dataset is provided by PolyAI under [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/LICENSE). The source files are not committed here; the preparation script documents the modifications to the training split.

Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., and Vulić, I. (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/).

The AWD-LSTM smoke test uses the [fastai text learner](https://docs.fast.ai/text/text.learner.html) and the pretrained language model associated with [ULMFiT](https://aclanthology.org/P18-1031/).

This project is developed with AI-assisted programming support. Results, experiment settings and limitations are documented so they can be independently checked.
