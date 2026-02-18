from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

from librispeech_semisup.data.tokenizer import SentencePieceTokenizer

NEG_INF = -1.0e9


def _log_add(a: float, b: float) -> float:
    if a <= NEG_INF:
        return b
    if b <= NEG_INF:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def build_unigram_lm(manifest_path: str | Path, tokenizer: SentencePieceTokenizer) -> Dict[int, float]:
    counts: Counter[int] = Counter()
    total = 0
    with Path(manifest_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            pieces = tokenizer.encode(text)
            for p in pieces:
                counts[p] += 1
                total += 1

    if total == 0:
        return {}

    vocab_size = tokenizer.vocab_size
    alpha = 0.1
    denom = total + alpha * vocab_size
    return {idx: math.log((counts.get(idx, 0) + alpha) / denom) for idx in range(vocab_size)}


def ctc_beam_search_unigram(
    log_probs: torch.Tensor,
    lm_log_probs: Dict[int, float],
    beam_width: int,
    lm_weight: float,
    blank_id: int = 0,
    topk_per_frame: int = 8,
) -> Tuple[List[int], float]:
    # log_probs shape: [T, V]
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}
    lm_default = math.log(1.0 / max(log_probs.shape[-1] - 1, 1))

    for t in range(log_probs.shape[0]):
        frame = log_probs[t]
        topk_vals, topk_idx = torch.topk(frame, k=min(topk_per_frame, frame.numel()))

        next_beams: Dict[Tuple[int, ...], Tuple[float, float]] = {}

        for prefix, (p_blank, p_non_blank) in beams.items():
            total = _log_add(p_blank, p_non_blank)

            curr_pb, curr_pnb = next_beams.get(prefix, (NEG_INF, NEG_INF))
            blank_logp = float(frame[blank_id].item())
            curr_pb = _log_add(curr_pb, total + blank_logp)
            next_beams[prefix] = (curr_pb, curr_pnb)

            for token_logp, token_idx in zip(topk_vals.tolist(), topk_idx.tolist()):
                token = int(token_idx)
                if token == blank_id:
                    continue

                last = prefix[-1] if prefix else None
                lm_bonus = lm_weight * lm_log_probs.get(token, lm_default)

                if token == last:
                    curr_pb2, curr_pnb2 = next_beams.get(prefix, (NEG_INF, NEG_INF))
                    curr_pnb2 = _log_add(curr_pnb2, p_non_blank + token_logp)
                    next_beams[prefix] = (curr_pb2, curr_pnb2)

                    ext_prefix = prefix + (token,)
                    ext_pb, ext_pnb = next_beams.get(ext_prefix, (NEG_INF, NEG_INF))
                    ext_pnb = _log_add(ext_pnb, p_blank + token_logp + lm_bonus)
                    next_beams[ext_prefix] = (ext_pb, ext_pnb)
                else:
                    ext_prefix = prefix + (token,)
                    ext_pb, ext_pnb = next_beams.get(ext_prefix, (NEG_INF, NEG_INF))
                    ext_pnb = _log_add(ext_pnb, total + token_logp + lm_bonus)
                    next_beams[ext_prefix] = (ext_pb, ext_pnb)

        ranked = sorted(
            next_beams.items(),
            key=lambda kv: _log_add(kv[1][0], kv[1][1]),
            reverse=True,
        )
        beams = dict(ranked[:beam_width])

    best_prefix, (best_pb, best_pnb) = max(beams.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1]))
    best_score = _log_add(best_pb, best_pnb)
    return list(best_prefix), best_score
