from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np
import torch


def set_reproducibility(cfg: Dict[str, Any]) -> None:
    project_cfg = cfg.get("project", {})
    training_cfg = cfg.get("training", {})

    seed = int(project_cfg.get("seed", 1337))
    deterministic = bool(project_cfg.get("deterministic", True))
    deterministic_algorithms = bool(training_cfg.get("deterministic_algorithms", False))

    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # Required for deterministic cuBLAS kernels on CUDA 10.2+.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic

    if deterministic_algorithms:
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(cfg: Dict[str, Any]) -> torch.device:
    project_cfg = cfg.get("project", {})
    requested = str(project_cfg.get("device", "auto")).lower()

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)
