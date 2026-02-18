from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from librispeech_semisup.config import ensure_directories, load_config
from librispeech_semisup.data.tokenizer import SentencePieceTokenizer, train_sentencepiece_from_manifest
from librispeech_semisup.experiments import (
    ABLATION_NO_FILTER_NAME,
    ABLATION_NO_LM_NAME,
    BASELINE_NAME,
    MAIN_NAME,
    load_experiments,
)
from librispeech_semisup.pseudo_label import generate_pseudo_labels
from librispeech_semisup.trainer import save_training_summary, train_experiment
from librispeech_semisup.utils.io import read_jsonl, write_jsonl
from librispeech_semisup.utils.logging import setup_logging
from librispeech_semisup.utils.repro import resolve_device, set_reproducibility

LOGGER = logging.getLogger(__name__)


def _merge_manifests(labeled_manifest: Path, pseudo_manifest: Path, output_manifest: Path) -> None:
    merged: List[Dict[str, Any]] = []
    for row in read_jsonl(labeled_manifest):
        row["sample_weight"] = 1.0
        merged.append(row)
    for row in read_jsonl(pseudo_manifest):
        if str(row.get("text", "")).strip():
            merged.append(row)
    write_jsonl(output_manifest, merged)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline + semi-supervised experiments")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_directories(cfg)
    setup_logging(Path(cfg["paths"]["logs_dir"]) / "train.log")
    set_reproducibility(cfg)
    device = resolve_device(cfg)

    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    checkpoints_dir = Path(cfg["paths"]["checkpoints_dir"])
    pseudo_dir = Path(cfg["paths"]["pseudo_labels_dir"])
    tokenizer_dir = artifacts_dir / "tokenizer"

    train_labeled_manifest = manifests_dir / "train_labeled.jsonl"
    train_unlabeled_manifest = manifests_dir / "train_unlabeled.jsonl"
    dev_manifest = manifests_dir / "dev-other.jsonl"

    tokenizer_model = tokenizer_dir / "tokenizer.model"
    if not tokenizer_model.exists():
        tokenizer_model = train_sentencepiece_from_manifest(
            manifest_path=train_labeled_manifest,
            output_dir=tokenizer_dir,
            vocab_size=int(cfg["tokenizer"]["vocab_size"]),
            model_type=str(cfg["tokenizer"].get("model_type", "unigram")),
            character_coverage=float(cfg["tokenizer"].get("character_coverage", 1.0)),
        )
    tokenizer = SentencePieceTokenizer(tokenizer_model)

    experiment_specs = load_experiments(cfg)
    required = [BASELINE_NAME, MAIN_NAME, ABLATION_NO_FILTER_NAME, ABLATION_NO_LM_NAME]
    for name in required:
        if name not in experiment_specs:
            raise RuntimeError(f"Missing required experiment in config: {name}")

    train_summary: List[Dict[str, Any]] = []
    registry: Dict[str, Any] = {"checkpoints": {}, "pseudo_stats": {}, "tokenizer_model": str(tokenizer_model)}

    baseline_ckpt = checkpoints_dir / BASELINE_NAME / "best.pt"
    baseline_result = train_experiment(
        cfg=cfg,
        experiment_name=BASELINE_NAME,
        train_manifest=str(train_labeled_manifest),
        dev_manifest=str(dev_manifest),
        tokenizer=tokenizer,
        checkpoint_path=str(baseline_ckpt),
        device=device,
    )
    train_summary.append(baseline_result)
    registry["checkpoints"][BASELINE_NAME] = str(baseline_ckpt)

    for exp_name in [MAIN_NAME, ABLATION_NO_FILTER_NAME, ABLATION_NO_LM_NAME]:
        spec = experiment_specs[exp_name]
        pseudo_manifest = pseudo_dir / f"{exp_name}.jsonl"
        pseudo_stats = generate_pseudo_labels(
            cfg=cfg,
            teacher_checkpoint=str(baseline_ckpt),
            tokenizer=tokenizer,
            unlabeled_manifest=str(train_unlabeled_manifest),
            output_manifest=str(pseudo_manifest),
            decoding_mode=spec.decoding,
            use_confidence_filtering=spec.use_confidence_filtering,
            device=device,
        )

        merged_manifest = manifests_dir / f"train_{exp_name}.jsonl"
        _merge_manifests(
            labeled_manifest=train_labeled_manifest,
            pseudo_manifest=pseudo_manifest,
            output_manifest=merged_manifest,
        )

        exp_ckpt = checkpoints_dir / exp_name / "best.pt"
        result = train_experiment(
            cfg=cfg,
            experiment_name=exp_name,
            train_manifest=str(merged_manifest),
            dev_manifest=str(dev_manifest),
            tokenizer=tokenizer,
            checkpoint_path=str(exp_ckpt),
            device=device,
        )
        train_summary.append(result)
        registry["checkpoints"][exp_name] = str(exp_ckpt)
        registry["pseudo_stats"][exp_name] = pseudo_stats

    save_training_summary(artifacts_dir / "training_summary.json", train_summary)
    (artifacts_dir / "experiment_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    LOGGER.info("Training complete. Registry written to %s", artifacts_dir / "experiment_registry.json")


if __name__ == "__main__":
    main()
