# Semi-Supervised Conformer CTC ASR

Semi-supervised Conformer CTC ASR with pseudo-labeling on LibriSpeech.

## Architecture

This project implements a semi-supervised speech recognition pipeline using a Conformer encoder with CTC loss. The approach treats `train-clean-100` as the labeled set and `train-clean-360` + `train-other-500` as unlabeled data. A supervised baseline model generates pseudo-labels for the unlabeled splits, which are then used to retrain with additional data.

Key components:

- **Conformer encoder** with CTC head over 80-dim log-mel features and SpecAugment (`src/librispeech_semisup/models/conformer_ctc.py`)
- **SentencePiece unigram tokenizer** with IDs shifted by +1 to reserve CTC blank=0 (`src/librispeech_semisup/data/tokenizer.py`)
- **Pseudo-label generation** with optional CTC beam search + unigram LM from labeled transcripts (`src/librispeech_semisup/pseudo_label.py`, `src/librispeech_semisup/decoding/beam_lm.py`)
- **Confidence filtering** to reject low-quality pseudo-labels based on confidence score, character rate, and non-empty constraints
- **Evaluation** with greedy CTC decoding, WER breakdown, RTF, and paired bootstrap significance testing (`src/librispeech_semisup/evaluator.py`, `src/librispeech_semisup/metrics.py`)

### Experiments

The pipeline runs four experiment configurations:

| Experiment | Description | Pseudo-label Decoding | Confidence Filtering |
|---|---|---|---|
| `baseline` | Supervised on labeled split only | N/A | N/A |
| `semisup_confidence_calibrated` | + pseudo-labels | LM beam search | Yes |
| `ablation_no_confidence_filtering` | + pseudo-labels | LM beam search | No |
| `ablation_no_lm_assisted_decoding` | + pseudo-labels | Greedy | Yes |

## Getting Started

### Prerequisites

- Python 3.10+
- CUDA-capable GPU recommended for full-scale training

### Setup

```bash
# Create virtual environment and install dependencies
make setup

# Or manually:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Download and Prepare LibriSpeech Data

```bash
make data CONFIG=configs/full.yaml
```

This downloads the LibriSpeech splits from [OpenSLR](https://openslr.elda.org/12/) with MD5 verification:
- `train-clean-100` (labeled)
- `train-clean-360`, `train-other-500` (unlabeled)
- `dev-clean`, `dev-other`, `test-clean`, `test-other` (evaluation)

### Train, Evaluate, and Report

```bash
# Run the full pipeline end-to-end
make all CONFIG=configs/full.yaml

# Or run each step individually:
make train CONFIG=configs/full.yaml
make eval CONFIG=configs/full.yaml
make report CONFIG=configs/full.yaml
```

Outputs are written to `artifacts/`, including training summaries, evaluation predictions, and a Markdown report.

## Configuration

All hyperparameters and experiment definitions are specified in YAML config files under `configs/`.

- **`configs/full.yaml`** — Full LibriSpeech pipeline (12-layer Conformer, 256-dim, 30 epochs, beam width 16)
- **`configs/smoke.yaml`** — Minimal synthetic data for quick integration testing

Key configuration sections:

| Section | Controls |
|---|---|
| `model.conformer` | Encoder dimensions, layers, attention heads, dropout |
| `training` | Epochs, batch size, learning rate, AMP, gradient clipping |
| `pseudo_labeling` | Confidence threshold, beam width, LM weight, character rate bounds |
| `experiments` | Which experiment variants to run |

See `configs/full.yaml` for the complete reference.

## Project Structure

```
├── configs/
│   ├── full.yaml              # Full LibriSpeech configuration
│   └── smoke.yaml             # Quick integration test config
├── scripts/
│   └── bootstrap_venv.sh      # Environment setup script
├── src/librispeech_semisup/
│   ├── cli/                   # Command-line entry points
│   ├── decoding/              # CTC beam search with LM
│   ├── models/                # Conformer CTC model
│   ├── utils/                 # I/O, logging, reproducibility
│   ├── config.py              # Configuration loading
│   ├── evaluator.py           # WER evaluation and bootstrap testing
│   ├── experiments.py         # Experiment orchestration
│   ├── metrics.py             # WER and significance metrics
│   ├── pseudo_label.py        # Pseudo-label generation
│   ├── reporting.py           # Markdown report generation
│   └── trainer.py             # Training loop with AdamW and AMP
├── Makefile
└── requirements.txt
```

## License

Dataset: LibriSpeech is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
