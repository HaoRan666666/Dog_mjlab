from dataclasses import asdict
import math
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict

from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from src.tasks.velocity.config.go2.gap_crossing_depth import GAP_TASK_ID


class GapDepthPpoTest(unittest.TestCase):
  def test_rollout_and_update_use_the_same_depth_contract(self):
    torch.manual_seed(19)
    obs = TensorDict({
      "actor": torch.randn(2, 135),
      "critic": torch.randn(2, 777),
      "depth_image": torch.randint(0, 256, (2, 2, 23, 44), dtype=torch.uint8),
    }, batch_size=[2])
    cfg = asdict(load_rl_cfg(GAP_TASK_ID))
    cfg["num_steps_per_env"] = 2
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
    vec_env = SimpleNamespace(num_envs=2, num_actions=12, cfg={}, get_observations=lambda: obs)
    algo = load_runner_cls(GAP_TASK_ID)(vec_env, cfg, device="cpu").alg
    encoder = algo.actor.cnns["depth_image"]
    with torch.no_grad():
      image = obs["depth_image"]
      torch.testing.assert_close(encoder(image), encoder(image.float() / 255))
      torch.testing.assert_close(encoder(image[:1]), encoder(image)[:1])
    self.assertFalse(algo.actor.is_recurrent)
    self.assertIsNone(algo.actor.get_hidden_state())

    dtypes = []
    hook = encoder.register_forward_pre_hook(lambda _module, args: dtypes.append(args[0].dtype))
    try:
      with torch.inference_mode():
        for _ in range(2):
          algo.act(obs)
          algo.process_env_step(obs, torch.tensor([0.2, -0.1]), torch.tensor([0, 1]), {})
        algo.compute_returns(obs)
      torch.testing.assert_close(algo.storage.observations["depth_image"][0], image)
      self.assertEqual(dtypes, [torch.uint8, torch.uint8])
      before_update = encoder.gru.weight_ih_l0.detach().clone()
      self.assertTrue(all(math.isfinite(loss) for loss in algo.update().values()))
      self.assertEqual(dtypes, [torch.uint8] * 4)
      self.assertFalse(torch.equal(before_update, encoder.gru.weight_ih_l0))
    finally:
      hook.remove()


if __name__ == "__main__":
  unittest.main()
