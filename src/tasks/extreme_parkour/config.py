"""Extreme Parkour Teacher with the Go2 stairs controller and gap courses."""

from dataclasses import replace

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import reset_root_state_uniform
from mjlab.managers import (
  CurriculumTermCfg, EventTermCfg, MetricsTermCfg, ObservationGroupCfg, ObservationTermCfg,
  RewardTermCfg, TerminationTermCfg,
)
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from src.assets.robots.unitree_go2.go2_constants import get_spec
from src.tasks.velocity.config.go2.stairs import unitree_go2_stairs_env_cfg
from src.terrains.extreme_parkour_gap import COLUMNS, parkour_gap_terrain_cfg

from . import mdp

TASK_ID = "Unitree-Go2-Extreme-Parkour-Gap-Teacher"


def _parkour_go2_spec() -> mujoco.MjSpec:
  spec = get_spec()
  body = spec.body("base_link")
  torso = spec.geom("base1_collision")
  # The original long box can exceed Warp's 50 hfield contacts per pair.
  # Divide it along x into three abutting boxes of identical combined size.
  # The XML's explicit base inertia and its visual meshes remain in force.
  torso.size[0] /= 3
  for index, side in ((4, -1), (5, 1)):
    position = torso.pos.copy()
    position[0] += side * 2 * torso.size[0]
    body.add_geom(
      name=f"base{index}_collision", type=torso.type, size=torso.size,
      pos=position, quat=torso.quat, group=torso.group,
      friction=torso.friction, solref=torso.solref, solimp=torso.solimp,
    )
  return spec


def gap_teacher_env_cfg(*, play: bool = False, columns: int | None = None) -> ManagerBasedRlEnvCfg:
  if columns is None:
    columns = 1 if play else COLUMNS
  stairs = unitree_go2_stairs_env_cfg(play=play)
  robot = stairs.scene.entities["robot"]
  robot.spec_fn = _parkour_go2_spec
  robot.collisions = tuple(replace(collision, condim=3, priority=1) for collision in robot.collisions)
  robot.init_state = replace(robot.init_state, pos=(0.0, 0.0, 0.42))
  ground = ContactMatch(mode="body", pattern="terrain")
  feet = ContactSensorCfg(
    name="parkour_feet", primary=ContactMatch(mode="geom", entity="robot", pattern=mdp.FOOT_GEOMS),
    secondary=ground, fields=("force",), reduce="netforce",
  )
  body = ContactSensorCfg(
    name="parkour_body", primary=ContactMatch(mode="geom", entity="robot", pattern=mdp.NONFOOT_GEOMS),
    secondary=ground, fields=("force",), reduce="netforce",
  )
  return ManagerBasedRlEnvCfg(
    seed=1, decimation=stairs.decimation, episode_length_s=20.0, scale_rewards_by_dt=False,
    scene=SceneCfg(
      num_envs=6144 if not play else 1,
      entities={"robot": robot}, sensors=(feet, body),
      terrain=TerrainEntityCfg(terrain_type="generator", terrain_generator=parkour_gap_terrain_cfg(columns), max_init_terrain_level=5),
    ),
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=stairs.sim.mujoco.timestep)),
    viewer=ViewerConfig(body_name="base_link", entity_name="robot", distance=3.0),
    observations={
      "teacher": ObservationGroupCfg(terms={"parkour": ObservationTermCfg(func=mdp.teacher_observation)}),
      "critic": ObservationGroupCfg(terms={"parkour": ObservationTermCfg(func=mdp.critic_observation)}),
    },
    commands={"parkour": mdp.GapCommandCfg(debug_vis=play)},
    actions=stairs.actions,
    events={
      "reset_base": EventTermCfg(func=reset_root_state_uniform, mode="reset", params={"pose_range": {}, "velocity_range": {}}),
      "reset_joints": EventTermCfg(func=mdp.reset_joints, mode="reset"),
      **{name: term for name, term in stairs.events.items() if term.mode in ("startup", "interval")},
      "record_dynamics": EventTermCfg(func=mdp.record_dynamics, mode="startup"),
    },
    rewards={"parkour": RewardTermCfg(func=mdp.total_reward, weight=1.0)},
    terminations={
      "pose_or_height": TerminationTermCfg(func=mdp.pose_termination),
      "course_timeout": TerminationTermCfg(func=mdp.course_timeout, time_out=True),
    },
    curriculum={"parkour": CurriculumTermCfg(func=mdp.terrain_curriculum)},
    metrics={"parkour_contact_buffer_usage": MetricsTermCfg(func=mdp.contact_buffer_usage, per_substep=True)},
  )


def gap_teacher_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    seed=1, experiment_name="go2_extreme_parkour_gap_teacher", logger="tensorboard", upload_model=False,
    obs_groups={"actor": ("teacher",), "critic": ("critic",)},
    actor=RslRlModelCfg(
      class_name="src.tasks.extreme_parkour.rl:ParkourActor", hidden_dims=(512, 256, 128),
      activation="elu", obs_normalization=False,
      distribution_cfg={"class_name": "src.tasks.extreme_parkour.rl:ReleaseGaussian", "init_std": 1.0, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False),
    algorithm=RslRlPpoAlgorithmCfg(
      class_name="src.tasks.extreme_parkour.rl:ParkourPPO", learning_rate=2.0e-4,
      num_learning_epochs=5, num_mini_batches=4, clip_param=0.2, entropy_coef=0.01,
      value_loss_coef=1.0, use_clipped_value_loss=True, gamma=0.99, lam=0.95,
      schedule="adaptive", desired_kl=0.01, max_grad_norm=1.0,
    ),
    num_steps_per_env=24, max_iterations=50000, save_interval=100,
  )
