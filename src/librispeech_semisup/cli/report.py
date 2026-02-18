from __future__ import annotations

import argparse
from pathlib import Path

from librispeech_semisup.config import ensure_directories, load_config
from librispeech_semisup.reporting import generate_report
from librispeech_semisup.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown report from results.json")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_directories(cfg)
    setup_logging(Path(cfg["paths"]["logs_dir"]) / "report.log")

    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    results_path = artifacts_dir / "results.json"
    report_path = artifacts_dir / "report.md"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing results file: {results_path}")

    generate_report(results_path=results_path, report_path=report_path)


if __name__ == "__main__":
    main()
