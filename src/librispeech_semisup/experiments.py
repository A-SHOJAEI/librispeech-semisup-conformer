from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


BASELINE_NAME = "baseline"
MAIN_NAME = "semisup_confidence_calibrated"
ABLATION_NO_FILTER_NAME = "ablation_no_confidence_filtering"
ABLATION_NO_LM_NAME = "ablation_no_lm_assisted_decoding"


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    kind: str
    use_confidence_filtering: bool
    decoding: str


def load_experiments(cfg: dict) -> Dict[str, ExperimentSpec]:
    specs: Dict[str, ExperimentSpec] = {}
    raw = cfg.get("experiments", {})
    for name, values in raw.items():
        specs[name] = ExperimentSpec(
            name=name,
            kind=str(values.get("type", "baseline")),
            use_confidence_filtering=bool(values.get("use_confidence_filtering", False)),
            decoding=str(values.get("decoding", "greedy")),
        )
    return specs
