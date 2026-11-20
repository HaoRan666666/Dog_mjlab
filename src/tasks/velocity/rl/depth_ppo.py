"""RSL-RL PPO with uint8 rollout storage for the depth encoder."""

import torch
from rsl_rl.algorithms import PPO


class StairsDepthPPO(PPO):
    """Preserve the depth dtype so sampling and training normalize it identically."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # RSL-RL's default float32 buffer preserves raw pixel values but bypasses
        # the depth encoder's uint8 normalization during PPO updates.
        observations = self.storage.observations
        observations["depth_image"] = torch.empty_like(observations["depth_image"], dtype=torch.uint8)
