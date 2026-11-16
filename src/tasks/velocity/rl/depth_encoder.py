# Adapted from RoboParty/P-BFM, commit 2aa985ac50162e446532d1e7231f81902c221e49.
# SPDX-License-Identifier: CC-BY-NC-4.0
# See docs/third_party/P-BFM-LICENSE.txt and docs/reports/PBFM_DEPTH_REPRODUCTION_REPORT.md.
# Source: agents/nn_models.py
from __future__ import annotations
import torch
from torch import nn
from rsl_rl.models.cnn_model import CNNModel

class _FixedAdaptiveAvgPool2x4(nn.Module):
    """ONNX-friendly adaptive 2x4 pooling for the fixed RP1 feature map."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = torch.stack((x[..., :5, :].mean(dim=-2),
                            x[..., 4:9, :].mean(dim=-2)), dim=-2)
        return torch.stack((rows[..., :4].mean(dim=-1),
                            rows[..., 4:8].mean(dim=-1),
                            rows[..., 8:12].mean(dim=-1),
                            rows[..., 12:16].mean(dim=-1)), dim=-1)


class SharedFrameDepthEncoder(nn.Module):
    """Shared per-frame CNN; concatenate features oldest to newest, without GRU.

    The frame CNN/projection follow P-BFM. Temporal concatenation replaces its
    recurrent encoder at the user's request; no additional trainable layer.
    """

    def __init__(self, *, channels: int = 8, height: int = 18, width: int = 32,
                 first_conv_stride: int = 1, frame_feature_dim: int = 256):
        super().__init__()
        if (channels, height, width, first_conv_stride, frame_feature_dim) != (8,18,32,1,256):
            raise ValueError("Pinned frame CNN requires 8x18x32, stride1, feature256")
        self.channels = int(channels)
        self.height = int(height)
        self.width = int(width)
        self.first_conv_stride = first_conv_stride
        self.frame_feature_dim = frame_feature_dim
        self.output_dim = self.channels * self.frame_feature_dim
        self.output_channels = None
        self.frame_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=first_conv_stride, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            _FixedAdaptiveAvgPool2x4(),
        )
        self.frame_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 4, frame_feature_dim),
            nn.ReLU(),
        )

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        if depth.dim() != 4 or depth.size(1) != 8 or depth.size(2) != 18 or depth.size(3) != 32:
            raise ValueError("Expected depth [B,8,18,32]")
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
        return frame_features.reshape(batch, self.output_dim)


class StairsDepthActor(CNNModel):
    """Use RSL's Actor, normalization and export with one shared frame encoder."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs):
        super().__init__(obs, obs_groups, obs_set, output_dim,
                         cnns={"depth_image": SharedFrameDepthEncoder()}, **kwargs)
