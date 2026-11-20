# Adapted from RoboParty/P-BFM, commit 2aa985ac50162e446532d1e7231f81902c221e49.
# SPDX-License-Identifier: CC-BY-NC-4.0
# See docs/third_party/P-BFM-LICENSE.txt and docs/reports/PBFM_DEPTH_REPRODUCTION_REPORT.md.
# Source: pbfm/agents/nn_models.py
from __future__ import annotations
import torch
from torch import nn
from rsl_rl.models.cnn_model import CNNModel

class _FixedAdaptiveAvgPool2x4(nn.Module):
    """ONNX-friendly adaptive 2x4 pooling, with bins fixed at construction."""

    def __init__(self, height: int, width: int):
        super().__init__()
        # Match AdaptiveAvgPool2d: floor starts and ceil ends (bins can overlap).
        self.row_bins = [(i * height // 2, ((i + 1) * height + 1) // 2) for i in range(2)]
        self.col_bins = [(i * width // 4, ((i + 1) * width + 3) // 4) for i in range(4)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = torch.stack([x[..., start:end, :].mean(dim=-2)
                            for start, end in self.row_bins], dim=-2)
        return torch.stack([rows[..., start:end].mean(dim=-1)
                            for start, end in self.col_bins], dim=-1)


class SharedFrameDepthEncoder(nn.Module):
    """Encode frames with a shared CNN, then aggregate them with P-BFM's GRU."""

    def __init__(self, *, channels: int = 2, height: int = 23, width: int = 44,
                 first_conv_stride: int = 1, frame_feature_dim: int = 256):
        super().__init__()
        if channels < 1 or height < 4 or width < 8:
            raise ValueError("Depth encoder requires positive frames and images at least 4x8")
        if (first_conv_stride, frame_feature_dim) != (1, 256):
            raise ValueError("Shared frame CNN requires stride1 and feature256")
        self.channels = int(channels)
        self.height = int(height)
        self.width = int(width)
        self.first_conv_stride = first_conv_stride
        self.frame_feature_dim = frame_feature_dim
        self.output_dim = 256
        self.output_channels = None
        self.frame_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=first_conv_stride, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            _FixedAdaptiveAvgPool2x4((height + 1) // 2, (width + 1) // 2),
        )
        self.frame_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 4, frame_feature_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(input_size=frame_feature_dim, hidden_size=self.output_dim, batch_first=True)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        if (depth.dim() != 4 or depth.size(1) != self.channels
                or depth.size(2) != self.height or depth.size(3) != self.width):
            raise ValueError("Expected depth [B,frames,height,width] matching the configured encoder")
        if depth.dtype == torch.uint8:
            depth = depth.float().div_(255.0)
        elif depth.is_floating_point():
            depth = depth.float()
        else:
            raise TypeError(f"Expected uint8 depth or normalized floating-point depth, got {depth.dtype}")
        batch, frames = depth.shape[:2]
        frame_features = self.frame_projection(
            self.frame_cnn(depth.reshape(batch * frames, 1, self.height, self.width))
        )
        sequence = frame_features.reshape(batch, frames, self.frame_feature_dim)
        # Each observation contains a complete oldest-to-newest depth stack.
        _, hidden = self.gru(sequence)
        return hidden[-1]


class StairsDepthActor(CNNModel):
    """Use RSL's Actor, normalization and export with one shared frame encoder."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs):
        frames, height, width = obs["depth_image"].shape[1:]
        super().__init__(obs, obs_groups, obs_set, output_dim,
                         cnns={"depth_image": SharedFrameDepthEncoder(
                             channels=frames, height=height, width=width)}, **kwargs)
