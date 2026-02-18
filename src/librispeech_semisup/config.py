from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    paths = cfg.setdefault("paths", {})
    project_root = Path.cwd()
    defaults = {
        "data_dir": project_root / "data",
        "manifests_dir": project_root / "data" / "manifests",
        "pseudo_labels_dir": project_root / "data" / "pseudo_labels",
        "artifacts_dir": project_root / "artifacts",
        "checkpoints_dir": project_root / "artifacts" / "checkpoints",
        "logs_dir": project_root / "artifacts" / "logs",
    }

    for key, value in defaults.items():
        paths[key] = str(Path(paths.get(key, value)))

    return cfg


def ensure_directories(cfg: Dict[str, Any]) -> None:
    for key in [
        "data_dir",
        "manifests_dir",
        "pseudo_labels_dir",
        "artifacts_dir",
        "checkpoints_dir",
        "logs_dir",
    ]:
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
