"""Regression coverage for matching online and replayed depth observations."""

import unittest

import torch
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from src.tasks.velocity.rl.depth_encoder import StairsDepthActor
from src.tasks.velocity.rl.depth_ppo import StairsDepthPPO


class DepthPPORolloutTest(unittest.TestCase):
    def test_replay_preserves_depth_and_reproduces_rollout_policy(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            obs = TensorDict(
                {
                    "actor": torch.randn(4, 3),
                    "critic": torch.randn(4, 7),
                    "depth_image": torch.randint(0, 256, (4, 2, 23, 44), dtype=torch.uint8),
                },
                batch_size=[4],
            )
            groups = {"actor": ["actor", "depth_image"], "critic": ["critic"]}
            # Isolate replay dtype from changes in the running normalizer.
            actor = StairsDepthActor(
                obs, groups, "actor", 12, hidden_dims=(16,), obs_normalization=False,
                distribution_cfg={"class_name": "GaussianDistribution"},
            )
            critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(16,))
            storage = RolloutStorage("rl", 4, 2, obs, [12])
            ppo = StairsDepthPPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2)
            first_conv = actor.cnns["depth_image"].frame_cnn[0].weight
            before = first_conv.detach().clone()

            with torch.inference_mode():
                for _ in range(2):
                    ppo.act(obs)
                    ppo.process_env_step(obs, torch.randn(4), torch.zeros(4), {})
                ppo.compute_returns(obs)

            self.assertEqual(storage.observations["depth_image"].dtype, torch.uint8)
            torch.testing.assert_close(storage.observations[0]["depth_image"], obs["depth_image"])
            metrics = ppo.update()

            self.assertLess(abs(metrics["diagnostics/pre_update_kl"]), 1e-6)
            self.assertEqual(metrics["diagnostics/pre_update_clip_fraction"], 0.0)
            self.assertGreater(metrics["diagnostics/first_conv_weight_grad_norm_post_clip"], 0.0)
            self.assertFalse(torch.equal(first_conv, before))
