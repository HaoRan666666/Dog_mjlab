"""Locate archived checkpoints and provide recovery instructions when absent."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = ROOT / "pretrained"


def require_checkpoint(path: Path) -> Path:
  if path.is_file():
    return path

  message = f"Checkpoint file not found: {path}"
  resolved = path.resolve()
  if resolved.is_relative_to(PRETRAINED):
    relative = resolved.relative_to(ROOT).as_posix()
    try:
      models = json.loads((PRETRAINED / "manifest.json").read_text(encoding="utf-8"))["models"]
    except (OSError, ValueError, KeyError):
      models = {}
    for name, model in models.items():
      for version, entry in model["versions"].items():
        if any(asset["path"] == relative for asset in entry["assets"]):
          if entry["status"] == "published":
            message += f"\nFrom the repository root: python scripts/models/download.py --model {name} --version {version}"
          else:
            message += f"\nRelease pending for {name} {version}. Restore the archived file from a checkout or backup. See pretrained/README.md."
          raise FileNotFoundError(message)
    message += "\nFrom the repository root: python scripts/models/download.py --list"
  raise FileNotFoundError(message)
