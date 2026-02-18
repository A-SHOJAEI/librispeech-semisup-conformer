from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

from librispeech_semisup.data.dataset import InferenceCollator, JsonlAudioDataset
from librispeech_semisup.data.tokenizer import SentencePieceTokenizer
from librispeech_semisup.decoding.beam_lm import build_unigram_lm, ctc_beam_search_unigram
from librispeech_semisup.trainer import build_model
from librispeech_semisup.utils.io import write_jsonl

LOGGER = logging.getLogger(__name__)


def _greedy_with_confidence(log_probs: torch.Tensor, blank_id: int = 0) -> tuple[List[int], float]:
    frame_log_probs, frame_tokens = torch.max(log_probs, dim=-1)
    frame_tokens_list = frame_tokens.tolist()
    frame_probs = torch.exp(frame_log_probs).tolist()

    collapsed: List[int] = []
    used_probs: List[float] = []
    prev = None

    for token, prob in zip(frame_tokens_list, frame_probs):
        if token == blank_id:
            prev = token
            continue
        if token != prev:
            collapsed.append(token)
            used_probs.append(float(prob))
        prev = token

    confidence = float(sum(used_probs) / len(used_probs)) if used_probs else 0.0
    return collapsed, confidence


def _beam_with_confidence(
    log_probs: torch.Tensor,
    lm_log_probs: Dict[int, float],
    beam_width: int,
    lm_weight: float,
    topk_per_frame: int,
    blank_id: int = 0,
) -> tuple[List[int], float]:
    tokens, score = ctc_beam_search_unigram(
        log_probs=log_probs,
        lm_log_probs=lm_log_probs,
        beam_width=beam_width,
        lm_weight=lm_weight,
        blank_id=blank_id,
        topk_per_frame=topk_per_frame,
    )
    avg_logp = score / max(log_probs.shape[0], 1)
    confidence = float(math.exp(avg_logp))
    confidence = max(0.0, min(1.0, confidence))
    return tokens, confidence


def generate_pseudo_labels(
    cfg: Dict[str, Any],
    teacher_checkpoint: str,
    tokenizer: SentencePieceTokenizer,
    unlabeled_manifest: str,
    output_manifest: str,
    decoding_mode: str,
    use_confidence_filtering: bool,
    device: torch.device,
) -> Dict[str, Any]:
    training_cfg = cfg["training"]
    pseudo_cfg = cfg["pseudo_labeling"]

    dataset = JsonlAudioDataset(
        manifest_path=unlabeled_manifest,
        sample_rate=int(cfg["model"]["sample_rate"]),
        require_text=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(training_cfg.get("num_workers", 0)),
        collate_fn=InferenceCollator(),
        pin_memory=torch.cuda.is_available(),
    )

    checkpoint = torch.load(teacher_checkpoint, map_location=device)
    model = build_model(cfg, vocab_size=checkpoint["vocab_size"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    lm_log_probs: Dict[int, float] = {}
    if decoding_mode == "lm_beam":
        lm_log_probs = build_unigram_lm(
            manifest_path=Path(cfg["paths"]["manifests_dir"]) / "train_labeled.jsonl",
            tokenizer=tokenizer,
        )

    min_conf = float(pseudo_cfg.get("min_confidence", 0.7))
    min_chars_per_sec = float(pseudo_cfg.get("min_chars_per_sec", 0.5))
    max_chars_per_sec = float(pseudo_cfg.get("max_chars_per_sec", 30.0))
    beam_width = int(pseudo_cfg.get("beam_width", 8))
    lm_weight = float(pseudo_cfg.get("lm_weight", 0.2))
    topk_per_frame = int(pseudo_cfg.get("topk_per_frame", 8))
    pseudo_weight = float(pseudo_cfg.get("sample_weight", 0.5))
    blank_id = int(training_cfg.get("ctc_blank_id", 0))

    rows: List[Dict[str, Any]] = []
    accepted = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            waveforms = batch["waveforms"].to(device)
            lengths = batch["waveform_lengths"].to(device)
            log_probs, out_lengths = model(waveforms, lengths)

            for i in range(log_probs.shape[0]):
                total += 1
                lp = log_probs[i, : out_lengths[i].item()].cpu()
                if decoding_mode == "lm_beam":
                    tokens, confidence = _beam_with_confidence(
                        lp,
                        lm_log_probs=lm_log_probs,
                        beam_width=beam_width,
                        lm_weight=lm_weight,
                        topk_per_frame=topk_per_frame,
                        blank_id=blank_id,
                    )
                elif decoding_mode == "greedy":
                    tokens, confidence = _greedy_with_confidence(lp, blank_id=blank_id)
                else:
                    raise ValueError(f"Unknown decoding mode: {decoding_mode}")

                text = tokenizer.decode(tokens)
                duration = float(batch["duration_sec"][i])
                chars_per_sec = len(text.replace(" ", "")) / max(duration, 1.0e-6)

                accept = True
                if use_confidence_filtering:
                    accept = (
                        confidence >= min_conf
                        and chars_per_sec >= min_chars_per_sec
                        and chars_per_sec <= max_chars_per_sec
                        and len(text) > 0
                    )

                if accept:
                    accepted += 1

                rows.append(
                    {
                        "utt_id": batch["utt_ids"][i],
                        "audio_filepath": batch["audio_filepaths"][i],
                        "split": batch["splits"][i],
                        "text": text if accept else "",
                        "reference_text": batch["reference_texts"][i],
                        "duration_sec": duration,
                        "labeled": accept,
                        "sample_weight": pseudo_weight,
                        "pseudo_confidence": confidence,
                        "chars_per_sec": chars_per_sec,
                        "accepted": accept,
                        "decoding": decoding_mode,
                    }
                )

    accepted_rows = [row for row in rows if row["accepted"]]
    write_jsonl(output_manifest, accepted_rows)

    stats = {
        "teacher_checkpoint": teacher_checkpoint,
        "decoding_mode": decoding_mode,
        "use_confidence_filtering": use_confidence_filtering,
        "total_unlabeled": total,
        "accepted": accepted,
        "acceptance_rate": (accepted / total) if total else 0.0,
        "output_manifest": str(output_manifest),
    }

    stats_path = Path(output_manifest).with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    LOGGER.info(
        "Pseudo-labels: decoding=%s filtering=%s accepted=%d/%d",
        decoding_mode,
        use_confidence_filtering,
        accepted,
        total,
    )

    return stats
