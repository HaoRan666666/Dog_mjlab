"""Existing Go2 stairs task with depth added only to the Actor's inputs."""

from dataclasses import fields, replace
from copy import deepcopy
from mjlab.utils.lab_api.math import quat_from_matrix
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from src.perception.depth_observation import DepthObservationEnvCfg, depth_image
from src.perception.depth_camera import torso_from_optical_rotation
from src.perception.instinct_direct_depth import (
  DirectDepthConfig, MAXCROP_PROFILE, PROOF_CAMERA_PROFILE, depth_config_for_profile,
)
from .stairs import unitree_go2_stairs_env_cfg
from .rl_cfg import unitree_go2_ppo_runner_cfg


def go2_depth_config():
  # Keep the previous float32 mount conversion, including its rounding.
  q = quat_from_matrix(torso_from_optical_rotation(30.0).float())[[1, 2, 3, 0]].tolist()
  cfg = depth_config_for_profile(MAXCROP_PROFILE, replace(
    DirectDepthConfig(), noise_profile="rp1_pufo", mount_body="base_link", mount_pos=(.34, 0., .04),
    optical_quat_torso_xyzw=tuple(q), include_geom_groups=(0,), exclude_parent_body=True,
  ))
  # Keep the existing installation, noise, sampling interval and delay settings.
  cfg = replace(
    cfg, processing_profile=PROOF_CAMERA_PROFILE,
    height=27, width=48, horizontal_fov_deg=87.0, vertical_fov_deg=58.0,
    crop=(2, 2, 2, 2), num_output_frames=2,
  )
  return replace(cfg, history_length=cfg.required_history_length)


def with_go2_depth_camera(original):
  """Attach camera observations without changing the task's policy input groups."""
  original = deepcopy(original)
  cfg = DepthObservationEnvCfg(
    **{f.name: getattr(original, f.name) for f in fields(original)},
    pb_depth=go2_depth_config(),
  )
  cfg.observations["depth_image"] = ObservationGroupCfg(
    terms={"image": ObservationTermCfg(func=depth_image)},
    concatenate_terms=True, enable_corruption=False,
  )
  return cfg


def unitree_go2_stairs_depth_env_cfg(play=False):
  cfg = with_go2_depth_camera(unitree_go2_stairs_env_cfg(play))
  cfg.scene.num_envs = 1 if play else 16
  if not play:
    cfg.curriculum["terrain_levels"].params["diagnostics"] = True
  return cfg


def unitree_go2_stairs_depth_runner_cfg():
  cfg = unitree_go2_ppo_runner_cfg("go2_stairs_depth")
  cfg.actor.class_name = "src.tasks.velocity.rl.depth_encoder:StairsDepthActor"
  cfg.algorithm.class_name = "src.tasks.velocity.rl.depth_ppo:StairsDepthPPO"
  cfg.obs_groups = {"actor": ("actor", "depth_image"), "critic": ("critic",)}
  return cfg
