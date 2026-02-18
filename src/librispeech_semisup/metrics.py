from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence

from jiwer import process_words


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def compute_wer_stats(references: Sequence[str], hypotheses: Sequence[str]) -> Dict[str, float]:
    if len(references) != len(hypotheses):
        raise ValueError("Reference and hypothesis lengths differ")

    total_sub = 0
    total_del = 0
    total_ins = 0
    total_words = 0

    for ref, hyp in zip(references, hypotheses):
        out = process_words(ref, hyp)
        total_sub += out.substitutions
        total_del += out.deletions
        total_ins += out.insertions
        total_words += out.hits + out.substitutions + out.deletions

    wer = safe_div(total_sub + total_del + total_ins, total_words)
    return {
        "wer": wer,
        "substitutions": float(total_sub),
        "deletions": float(total_del),
        "insertions": float(total_ins),
        "reference_words": float(total_words),
    }


def per_utterance_counts(references: Sequence[str], hypotheses: Sequence[str]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for ref, hyp in zip(references, hypotheses):
        out = process_words(ref, hyp)
        n = out.hits + out.substitutions + out.deletions
        rows.append(
            {
                "s": float(out.substitutions),
                "d": float(out.deletions),
                "i": float(out.insertions),
                "n": float(n),
            }
        )
    return rows


def bootstrap_paired_wer(
    baseline_counts: Sequence[Dict[str, float]],
    candidate_counts: Sequence[Dict[str, float]],
    num_samples: int,
    seed: int,
) -> Dict[str, float]:
    if len(baseline_counts) != len(candidate_counts):
        raise ValueError("Paired bootstrap requires aligned arrays")
    if not baseline_counts:
        return {"p_value": 1.0, "delta_mean": 0.0, "delta_ci_low": 0.0, "delta_ci_high": 0.0}

    rng = random.Random(seed)
    n = len(baseline_counts)
    deltas: List[float] = []

    for _ in range(num_samples):
        indices = [rng.randrange(n) for _ in range(n)]
        b_err = 0.0
        b_ref = 0.0
        c_err = 0.0
        c_ref = 0.0
        for idx in indices:
            b = baseline_counts[idx]
            c = candidate_counts[idx]
            b_err += b["s"] + b["d"] + b["i"]
            b_ref += b["n"]
            c_err += c["s"] + c["d"] + c["i"]
            c_ref += c["n"]
        b_wer = safe_div(b_err, b_ref)
        c_wer = safe_div(c_err, c_ref)
        deltas.append(c_wer - b_wer)

    deltas_sorted = sorted(deltas)
    low_idx = max(0, int(math.floor(0.025 * len(deltas_sorted))) - 1)
    high_idx = min(len(deltas_sorted) - 1, int(math.ceil(0.975 * len(deltas_sorted))) - 1)
    p_value = sum(1 for d in deltas if d >= 0.0) / len(deltas)

    return {
        "p_value": float(p_value),
        "delta_mean": float(sum(deltas) / len(deltas)),
        "delta_ci_low": float(deltas_sorted[low_idx]),
        "delta_ci_high": float(deltas_sorted[high_idx]),
    }
