from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def _fmt_pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def build_report(results: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# LibriSpeech Semi-Supervised Conformer Report")
    lines.append("")
    lines.append(f"Generated: {results['generated_at_utc']}")
    lines.append("")
    lines.append("## Test WER and Runtime")
    lines.append("")
    lines.append("| Experiment | test-clean WER | test-other WER | test-clean RTF | test-other RTF | Pseudo-label acceptance |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    for exp_name, exp in results["experiments"].items():
        clean = exp["metrics"]["test-clean"]
        other = exp["metrics"]["test-other"]
        lines.append(
            "| {name} | {clean_wer} | {other_wer} | {clean_rtf:.3f} | {other_rtf:.3f} | {acc} |".format(
                name=exp_name,
                clean_wer=_fmt_pct(clean["wer"]),
                other_wer=_fmt_pct(other["wer"]),
                clean_rtf=float(clean["rtf"]),
                other_rtf=float(other["rtf"]),
                acc=_fmt_pct(float(exp.get("pseudo_label_acceptance_rate", 0.0))),
            )
        )

    lines.append("")
    lines.append("## Relative WER Reduction vs Baseline")
    lines.append("")
    lines.append("| Experiment | test-clean | test-other |")
    lines.append("|---|---:|---:|")
    for exp_name, exp in results["experiments"].items():
        rel = exp.get("relative_to_baseline", {})
        lines.append(
            f"| {exp_name} | {_fmt_pct(float(rel.get('relative_wer_reduction_test-clean', 0.0)))} | {_fmt_pct(float(rel.get('relative_wer_reduction_test-other', 0.0)))} |"
        )

    if results.get("significance"):
        lines.append("")
        lines.append("## Paired Bootstrap Significance (candidate - baseline WER)")
        lines.append("")
        lines.append("| Experiment | Split | p-value (H0: no improvement) | Delta Mean | 95% CI |")
        lines.append("|---|---|---:|---:|---:|")
        for exp_name, split_stats in results["significance"].items():
            for split, stats in split_stats.items():
                lines.append(
                    "| {exp} | {split} | {p:.4f} | {mean:.4f} | [{lo:.4f}, {hi:.4f}] |".format(
                        exp=exp_name,
                        split=split,
                        p=float(stats["p_value"]),
                        mean=float(stats["delta_mean"]),
                        lo=float(stats["delta_ci_low"]),
                        hi=float(stats["delta_ci_high"]),
                    )
                )

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Baseline: supervised Conformer-CTC on train-clean-100.")
    lines.append("- Main model: confidence-calibrated pseudo-labeling on 860h unlabeled splits.")
    lines.append("- Ablations: no confidence filtering; no LM-assisted pseudo-label decoding (greedy CTC).")
    return "\n".join(lines) + "\n"


def generate_report(results_path: str | Path, report_path: str | Path) -> None:
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    report = build_report(data)
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
