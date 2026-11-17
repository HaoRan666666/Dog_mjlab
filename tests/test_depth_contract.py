"""Depth geometry, temporal sampling and encoder/export regression checks.

Run: uv run python -m unittest discover -s tests -p 'test_depth_contract.py'
"""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from src.perception.depth_camera import optical_rays_from_intrinsics
from src.perception.instinct_direct_depth import DirectDepthRuntime, preprocess_depth
from src.tasks.velocity.config.go2.stairs_depth import go2_depth_config
from src.tasks.velocity.rl.depth_encoder import SharedFrameDepthEncoder, _FixedAdaptiveAvgPool2x4


class DepthContractTests(unittest.TestCase):
    def test_geometry_and_crop(self):
        cfg = go2_depth_config()
        cfg.validate()
        self.assertEqual((cfg.height, cfg.width), (27, 48))
        self.assertEqual((cfg.horizontal_fov_deg, cfg.vertical_fov_deg), (87., 58.))
        self.assertEqual(cfg.observation_shape, (2, 23, 44))
        self.assertEqual(cfg.crop, (2, 2, 2, 2))
        # Values outside the crop cannot affect preprocessing inside the crop.
        raw = torch.full((2, 27, 48), 2.5)
        raw[:, 2:-2, 2:-2] = 1.
        expected = torch.full((2, 23, 44), 102, dtype=torch.uint8)
        torch.testing.assert_close(preprocess_depth(raw, cfg, enable_noise=False), expected)
        invalid = torch.full_like(raw, float('nan'))
        self.assertTrue((preprocess_depth(invalid, cfg, enable_noise=False) == 255).all())

    def test_history_capacity_validation(self):
        cfg = go2_depth_config()
        self.assertEqual(cfg.sampled_ages, (5, 0))
        self.assertEqual(cfg.delayed_frame_ranges, (0, 1))
        self.assertEqual(cfg.history_length, 7)
        with self.assertRaisesRegex(ValueError, 'at least 7'):
            replace(cfg, history_length=6).validate()

    def test_history_wrap_delay_and_partial_reset(self):
        cfg = go2_depth_config()
        ray_z = optical_rays_from_intrinsics(cfg.camera_config(), device='cpu', dtype=torch.float32)[..., 2]
        for delay in (0, 1):
            with self.subTest(delay=delay):
                runtime = DirectDepthRuntime(2, 'cpu', cfg, enable_noise=False, fixed_delay_frames=delay)
                sensor = SimpleNamespace(data=SimpleNamespace(distances=torch.zeros(2, 27, 48)))
                def set_frame(value):
                    sensor.data.distances[:] = value / ray_z
                def image(value):
                    return preprocess_depth(torch.full((2, 27, 48), value), cfg, enable_noise=False)
                set_frame(.2)
                runtime.reset_from_sensor(sensor, torch.arange(2))
                torch.testing.assert_close(runtime.observation(), image(.2)[:, None].expand(-1, 2, -1, -1))
                samples = [image(.2)]
                for step in range(1, 18):
                    value = .2 + step * .1
                    set_frame(value)
                    samples.append(image(value))
                    runtime.append_from_sensor(sensor)
                    expected = torch.stack([samples[max(0, step-age-delay)] for age in (5, 0)], dim=1)
                    torch.testing.assert_close(runtime.observation(), expected)
                old_other = runtime.observation()[0].clone()
                old_sample = runtime.observation().clone()
                set_frame(2.3)
                runtime.reset_from_sensor(sensor, torch.tensor([1]))
                torch.testing.assert_close(runtime.observation()[0], old_other)
                torch.testing.assert_close(runtime.observation()[1], image(2.3)[1, None].expand(2, -1, -1))
                self.assertFalse(torch.equal(old_sample[1], runtime.observation()[1]))

    def test_pooling_matches_adaptive_including_gradients(self):
        for height, width in ((9, 16), (12, 22)):
            x = torch.randn(2, 64, height, width, requires_grad=True)
            actual = _FixedAdaptiveAvgPool2x4(height, width)(x)
            expected = F.adaptive_avg_pool2d(x, (2, 4))
            torch.testing.assert_close(actual, expected)
            grad = torch.randn_like(actual)
            g_actual, = torch.autograd.grad(actual, x, grad, retain_graph=True)
            g_expected, = torch.autograd.grad(expected, x, grad)
            torch.testing.assert_close(g_actual, g_expected)

    def test_encoder_normalization_temporal_order_and_jit(self):
        encoder = SharedFrameDepthEncoder()
        depth = torch.randint(0, 256, (3, 2, 23, 44), dtype=torch.uint8)
        output = encoder(depth)
        self.assertEqual(output.shape, (3, 512))
        torch.testing.assert_close(output, encoder(depth.float()/255))
        torch.testing.assert_close(encoder(depth.flip(1)), output.reshape(3, 2, 256).flip(1).reshape(3, 512))
        torch.testing.assert_close(torch.jit.script(encoder)(depth), output)
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters()))
        with self.assertRaises(ValueError):
            encoder(torch.zeros(3, 8, 18, 32))


if __name__ == '__main__':
    unittest.main()
