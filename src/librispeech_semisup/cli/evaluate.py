from __future__ import annotations

import argparse
import json
from pathlib import Path

from librispeech_semisup.config import ensure_directories, load_config
from librispeech_semisup.data.tokenizer import SentencePieceTokenizer
from librispeech_semisup.evaluator import evaluate_experiments
from librispeech_semisup.utils.logging import setup_logging
from librispeech_semisup.utils.repro import resolve_device, set_reproducibility


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained experiments")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_directories(cfg)
    setup_logging(Path(cfg["paths"]["logs_dir"]) / "evaluate.log")
    set_reproducibility(cfg)
    device = resolve_device(cfg)

    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    registry_path = artifacts_dir / "experiment_registry.json"
    if not registry_path.exists():
        raise FileNotFoundError(f"Missing training registry: {registry_path}")

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    tokenizer = SentencePieceTokenizer(registry["tokenizer_model"])

    evaluate_experiments(
        cfg=cfg,
        experiment_checkpoints=registry["checkpoints"],
        tokenizer=tokenizer,
        pseudo_stats=registry.get("pseudo_stats", {}),
        device=device,
    )


if __name__ == "__main__":
    main()
