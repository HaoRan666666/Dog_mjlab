"""Validate every local task, optionally constructing and stepping its environment."""

import argparse
import json
import traceback
from pathlib import Path

import mujoco
import torch
import src.tasks  # noqa: F401: upstream task discovery
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from src.assets.robots.unitree_go2.go2_constants import GO2_XML


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--simulate", action="store_true")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  results = {}
  for task in (name for name in list_tasks() if name.startswith("Unitree-")):
    result = results[task] = {}
    for play in (False, True):
      mode = "play" if play else "train"
      env = None
      try:
        cfg = load_env_cfg(task, play=play)
        agent = load_rl_cfg(task)
        assert load_runner_cls(task) is not None
        assert agent.num_steps_per_env > 0
        model = Entity(cfg.scene.entities["robot"]).spec.compile()
        assert model.nu == 12, model.nu
        result[mode] = {"configuration": "passed", "robot_actuators": model.nu}
        if args.simulate:
          cfg.scene.num_envs = 2
          env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
          env.reset()
          env.step(torch.zeros(env.action_space.shape, device=args.device))
          result[mode]["simulation"] = "passed"
      except Exception:
        result[mode + "_error"] = traceback.format_exc()
      finally:
        if env is not None:
          env.close()
  for xml in GO2_XML.parent.glob("*.xml"):
    mujoco.MjModel.from_xml_path(str(xml))
  report = json.dumps(results, indent=2)
  print(report)
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report + "\n")
  return int(not results or any(key.endswith("_error") for r in results.values() for key in r))


if __name__ == "__main__":
  raise SystemExit(main())
