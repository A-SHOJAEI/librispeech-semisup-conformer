from __future__ import annotations

from typing import List, Tuple

import torch
import torchaudio
from torch import nn


class ConformerCTC(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        sample_rate: int,
        n_mels: int,
        encoder_dim: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int,
        depthwise_conv_kernel_size: int,
        dropout: float,
        n_fft: int = 400,
        hop_length: int = 160,
        specaug_freq_masks: int = 2,
        specaug_time_masks: int = 2,
    ) -> None:
        super().__init__()
        self.hop_length = hop_length

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.freq_masks = nn.ModuleList(
            [torchaudio.transforms.FrequencyMasking(freq_mask_param=18) for _ in range(specaug_freq_masks)]
        )
        self.time_masks = nn.ModuleList(
            [torchaudio.transforms.TimeMasking(time_mask_param=40) for _ in range(specaug_time_masks)]
        )

        self.input_proj = nn.Linear(n_mels, encoder_dim)
        self.encoder = torchaudio.models.Conformer(
            input_dim=encoder_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=depthwise_conv_kernel_size,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(encoder_dim, vocab_size)

    def _extract_features(self, waveforms: torch.Tensor, training: bool) -> torch.Tensor:
        mel = self.mel(waveforms)
        features = torch.log(torch.clamp(mel, min=1.0e-5))
        if training:
            for mask in self.freq_masks:
                features = mask(features)
            for mask in self.time_masks:
                features = mask(features)
        return features.transpose(1, 2)

    def forward(self, waveforms: torch.Tensor, waveform_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self._extract_features(waveforms, training=self.training)
        frame_lengths = torch.div(
            waveform_lengths,
            self.hop_length,
            rounding_mode="floor",
        ) + 1

        encoded_in = self.input_proj(features)
        encoded_out, out_lengths = self.encoder(encoded_in, frame_lengths)
        logits = self.classifier(self.dropout(encoded_out))
        log_probs = logits.log_softmax(dim=-1)
        return log_probs, out_lengths


def ctc_greedy_decode(log_probs: torch.Tensor, blank_id: int = 0) -> List[List[int]]:
    # log_probs: [B, T, V]
    best = torch.argmax(log_probs, dim=-1)
    all_tokens: List[List[int]] = []

    for seq in best.tolist():
        collapsed: List[int] = []
        prev = None
        for token in seq:
            if token == blank_id:
                prev = token
                continue
            if token != prev:
                collapsed.append(token)
            prev = token
        all_tokens.append(collapsed)
    return all_tokens
