from __future__ import annotations

import argparse
import logging
from pathlib import Path

from librispeech_semisup.config import ensure_directories, load_config
from librispeech_semisup.data.download import download_and_prepare_librispeech
from librispeech_semisup.data.manifests import build_librispeech_manifests, create_synthetic_manifests
from librispeech_semisup.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare datasets and manifests.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_directories(cfg)
    setup_logging(Path(cfg["paths"]["logs_dir"]) / "prepare_data.log")

    mode = str(cfg["data"]["mode"]).lower()
    if mode == "synthetic":
        LOGGER.info("Preparing synthetic smoke dataset")
        create_synthetic_manifests(cfg)
    elif mode == "librispeech":
        LOGGER.info("Downloading and preparing LibriSpeech")
        download_and_prepare_librispeech(cfg)
        build_librispeech_manifests(cfg)
    else:
        raise ValueError(f"Unsupported data.mode: {mode}")


if __name__ == "__main__":
    main()
