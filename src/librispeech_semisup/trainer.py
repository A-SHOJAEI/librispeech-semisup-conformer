from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from librispeech_semisup.data.dataset import CtcCollator, JsonlAudioDataset
from librispeech_semisup.data.tokenizer import SentencePieceTokenizer
from librispeech_semisup.metrics import compute_wer_stats
from librispeech_semisup.models.conformer_ctc import ConformerCTC, ctc_greedy_decode

LOGGER = logging.getLogger(__name__)


def _build_dataloader(
    manifest_path: str,
    tokenizer: SentencePieceTokenizer,
    batch_size: int,
    sample_rate: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = JsonlAudioDataset(manifest_path=manifest_path, sample_rate=sample_rate, require_text=True)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=CtcCollator(tokenizer),
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def build_model(cfg: Dict[str, Any], vocab_size: int) -> ConformerCTC:
    model_cfg = cfg["model"]
    conformer_cfg = model_cfg["conformer"]
    return ConformerCTC(
        vocab_size=vocab_size,
        sample_rate=int(model_cfg["sample_rate"]),
        n_mels=int(model_cfg["n_mels"]),
        encoder_dim=int(conformer_cfg["encoder_dim"]),
        num_heads=int(conformer_cfg["num_heads"]),
        ffn_dim=int(conformer_cfg["ffn_dim"]),
        num_layers=int(conformer_cfg["num_layers"]),
        depthwise_conv_kernel_size=int(conformer_cfg["depthwise_conv_kernel_size"]),
        dropout=float(conformer_cfg["dropout"]),
        n_fft=int(model_cfg.get("n_fft", 400)),
        hop_length=int(model_cfg.get("hop_length", 160)),
        specaug_freq_masks=int(model_cfg.get("specaug_freq_masks", 2)),
        specaug_time_masks=int(model_cfg.get("specaug_time_masks", 2)),
    )


def _decode_batch(tokenizer: SentencePieceTokenizer, log_probs: torch.Tensor) -> List[str]:
    token_ids = ctc_greedy_decode(log_probs)
    return [tokenizer.decode(ids) for ids in token_ids]


def _evaluate_dev(
    model: nn.Module,
    loader: DataLoader,
    tokenizer: SentencePieceTokenizer,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    refs: List[str] = []
    hyps: List[str] = []

    with torch.no_grad():
        for batch in loader:
            waveforms = batch["waveforms"].to(device)
            lengths = batch["waveform_lengths"].to(device)
            log_probs, _ = model(waveforms, lengths)
            decoded = _decode_batch(tokenizer, log_probs.cpu())
            refs.extend(batch["texts"])
            hyps.extend(decoded)

    return compute_wer_stats(refs, hyps)


def train_experiment(
    cfg: Dict[str, Any],
    experiment_name: str,
    train_manifest: str,
    dev_manifest: str,
    tokenizer: SentencePieceTokenizer,
    checkpoint_path: str,
    device: torch.device,
) -> Dict[str, Any]:
    training_cfg = cfg["training"]
    seed = int(cfg.get("project", {}).get("seed", 1337))

    batch_size = int(training_cfg["batch_size"])
    num_workers = int(training_cfg.get("num_workers", 0))
    sample_rate = int(cfg["model"]["sample_rate"])
    epochs = int(training_cfg["epochs"])
    lr = float(training_cfg["lr"])
    weight_decay = float(training_cfg["weight_decay"])
    grad_clip = float(training_cfg.get("grad_clip", 5.0))
    blank_id = int(training_cfg.get("ctc_blank_id", 0))
    amp_enabled = bool(training_cfg.get("amp", True) and device.type == "cuda")

    train_loader = _build_dataloader(
        manifest_path=train_manifest,
        tokenizer=tokenizer,
        batch_size=batch_size,
        sample_rate=sample_rate,
        num_workers=num_workers,
        shuffle=True,
        seed=seed,
    )
    dev_loader = _build_dataloader(
        manifest_path=dev_manifest,
        tokenizer=tokenizer,
        batch_size=batch_size,
        sample_rate=sample_rate,
        num_workers=num_workers,
        shuffle=False,
        seed=seed,
    )

    model = build_model(cfg, vocab_size=tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = GradScaler(enabled=amp_enabled)
    ctc_loss = nn.CTCLoss(blank=blank_id, reduction="none", zero_infinity=True)

    best_dev_wer = float("inf")
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        denom = 0.0
        t0 = time.time()

        for batch in train_loader:
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            sample_weights = batch["sample_weights"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=amp_enabled):
                log_probs, out_lengths = model(waveforms, waveform_lengths)
                loss_per_item = ctc_loss(
                    log_probs.transpose(0, 1),
                    targets,
                    out_lengths,
                    target_lengths,
                )
                weighted_loss = (loss_per_item * sample_weights).sum() / sample_weights.sum().clamp_min(1.0)

            scaler.scale(weighted_loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float((loss_per_item * sample_weights).sum().item())
            denom += float(sample_weights.sum().item())

        train_loss = running_loss / max(denom, 1.0)
        dev_stats = _evaluate_dev(model, dev_loader, tokenizer, device)
        dev_wer = float(dev_stats["wer"])
        elapsed = time.time() - t0

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "dev_wer": dev_wer,
                "epoch_seconds": float(elapsed),
            }
        )

        LOGGER.info(
            "exp=%s epoch=%d train_loss=%.4f dev_wer=%.4f time=%.1fs",
            experiment_name,
            epoch,
            train_loss,
            dev_wer,
            elapsed,
        )

        if dev_wer < best_dev_wer:
            best_dev_wer = dev_wer
            checkpoint = {
                "experiment": experiment_name,
                "model_state_dict": model.state_dict(),
                "config": cfg,
                "vocab_size": tokenizer.vocab_size,
                "best_dev_wer": best_dev_wer,
                "history": history,
            }
            checkpoint_out = Path(checkpoint_path)
            checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, checkpoint_out)

    output = {
        "experiment": experiment_name,
        "best_dev_wer": best_dev_wer,
        "history": history,
        "checkpoint_path": checkpoint_path,
    }
    return output


def save_training_summary(path: str | Path, rows: List[Dict[str, Any]]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
