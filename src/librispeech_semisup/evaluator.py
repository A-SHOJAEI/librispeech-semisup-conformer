from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

from librispeech_semisup.data.dataset import InferenceCollator, JsonlAudioDataset
from librispeech_semisup.data.tokenizer import SentencePieceTokenizer
from librispeech_semisup.metrics import bootstrap_paired_wer, compute_wer_stats, per_utterance_counts
from librispeech_semisup.models.conformer_ctc import ctc_greedy_decode
from librispeech_semisup.trainer import build_model
from librispeech_semisup.utils.io import write_jsonl

LOGGER = logging.getLogger(__name__)


TEST_SPLITS = ["test-clean", "test-other"]


def _decode(tokenizer: SentencePieceTokenizer, log_probs: torch.Tensor) -> List[str]:
    tokens = ctc_greedy_decode(log_probs)
    return [tokenizer.decode(seq) for seq in tokens]


def _evaluate_split(
    model: torch.nn.Module,
    tokenizer: SentencePieceTokenizer,
    manifest_path: Path,
    sample_rate: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], List[Dict[str, float]]]:
    dataset = JsonlAudioDataset(manifest_path=manifest_path, sample_rate=sample_rate, require_text=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=InferenceCollator(),
        pin_memory=torch.cuda.is_available(),
    )

    refs: List[str] = []
    hyps: List[str] = []
    utt_ids: List[str] = []
    total_infer_sec = 0.0
    total_audio_sec = 0.0

    model.eval()
    with torch.no_grad():
        for batch in loader:
            waveforms = batch["waveforms"].to(device)
            lengths = batch["waveform_lengths"].to(device)

            t0 = time.perf_counter()
            log_probs, out_lengths = model(waveforms, lengths)
            total_infer_sec += time.perf_counter() - t0

            decoded = _decode(tokenizer, log_probs.cpu())

            for i, hyp in enumerate(decoded):
                ref = batch["texts"][i]
                refs.append(ref)
                hyps.append(hyp)
                utt_ids.append(batch["utt_ids"][i])
                total_audio_sec += float(batch["duration_sec"][i])

    wer_stats = compute_wer_stats(refs, hyps)
    wer_stats["rtf"] = total_infer_sec / max(total_audio_sec, 1.0e-8)

    predictions: List[Dict[str, Any]] = []
    for utt_id, ref, hyp in zip(utt_ids, refs, hyps):
        predictions.append({"utt_id": utt_id, "reference": ref, "hypothesis": hyp})

    per_utt = per_utterance_counts(refs, hyps)
    for item, utt_id in zip(per_utt, utt_ids):
        item["utt_id"] = utt_id

    return wer_stats, predictions, per_utt


def evaluate_experiments(
    cfg: Dict[str, Any],
    experiment_checkpoints: Dict[str, str],
    tokenizer: SentencePieceTokenizer,
    pseudo_stats: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    eval_dir = artifacts_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"].get("num_workers", 0))
    sample_rate = int(cfg["model"]["sample_rate"])

    results: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "experiments": {},
        "significance": {},
    }

    paired_counts: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for exp_name, ckpt_path in experiment_checkpoints.items():
        checkpoint = torch.load(ckpt_path, map_location=device)
        model = build_model(cfg, vocab_size=checkpoint["vocab_size"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])

        exp_metrics: Dict[str, Dict[str, float]] = {}
        paired_counts[exp_name] = {}

        for split in TEST_SPLITS:
            split_manifest = manifests_dir / f"{split}.jsonl"
            split_metrics, predictions, counts = _evaluate_split(
                model=model,
                tokenizer=tokenizer,
                manifest_path=split_manifest,
                sample_rate=sample_rate,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
            )
            exp_metrics[split] = split_metrics
            write_jsonl(eval_dir / exp_name / f"{split}_predictions.jsonl", predictions)
            paired_counts[exp_name][split] = {row["utt_id"]: row for row in counts}

        results["experiments"][exp_name] = {
            "metrics": exp_metrics,
            "pseudo_label_acceptance_rate": float(pseudo_stats.get(exp_name, {}).get("acceptance_rate", 0.0)),
            "checkpoint_path": ckpt_path,
        }

    baseline_name = "baseline"
    baseline = results["experiments"].get(baseline_name)
    if baseline is None:
        raise RuntimeError("Baseline results missing; cannot compute relative metrics")

    baseline_metrics = baseline["metrics"]
    bootstrap_samples = int(cfg.get("evaluation", {}).get("bootstrap_samples", 1000))
    seed = int(cfg.get("project", {}).get("seed", 1337))

    for exp_name, exp_result in results["experiments"].items():
        rel: Dict[str, float] = {}
        for split in TEST_SPLITS:
            base_wer = float(baseline_metrics[split]["wer"])
            cand_wer = float(exp_result["metrics"][split]["wer"])
            rel_key = f"relative_wer_reduction_{split}"
            rel[rel_key] = ((base_wer - cand_wer) / base_wer) if base_wer > 0 else 0.0
        exp_result["relative_to_baseline"] = rel

        if exp_name == baseline_name:
            continue

        results["significance"][exp_name] = {}
        for split in TEST_SPLITS:
            base_map = paired_counts[baseline_name][split]
            cand_map = paired_counts[exp_name][split]
            utt_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))
            base_counts = [base_map[u] for u in utt_ids]
            cand_counts = [cand_map[u] for u in utt_ids]
            sig = bootstrap_paired_wer(
                baseline_counts=base_counts,
                candidate_counts=cand_counts,
                num_samples=bootstrap_samples,
                seed=seed,
            )
            results["significance"][exp_name][split] = sig

    out_path = artifacts_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", out_path)
    return results
