#!/usr/bin/env python3
"""Download the versioned model assets listed in pretrained/manifest.json."""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "pretrained" / "manifest.json"
BLOCK_SIZE = 1024 * 1024


def read_manifest():
  return json.loads(MANIFEST.read_text(encoding="utf-8"))


def asset_path(relative):
  path = ROOT / relative
  pretrained = ROOT / "pretrained"
  resolved = path.resolve()
  if not resolved.is_relative_to(pretrained) or resolved == pretrained:
    raise ValueError(f"Asset path must stay inside pretrained/: {relative}")
  return path


def sha256(path):
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
      digest.update(block)
  return digest.hexdigest()


def matches(path, asset):
  return (path.is_file() and path.stat().st_size == asset["size"]
          and sha256(path) == asset["sha256"])


def fetch(url, output, asset, progress=True):
  """Stream into a temporary file and verify it before installation."""
  digest = hashlib.sha256()
  received = 0
  request = Request(url, headers={"User-Agent": "Dog_mjlab-models/1"})
  with urlopen(request, timeout=30) as response:
    for block in iter(lambda: response.read(BLOCK_SIZE), b""):
      received += len(block)
      if received > asset["size"]:
        raise ValueError("Download is larger than the manifest size")
      output.write(block)
      digest.update(block)
      if progress:
        print(f"\r{asset['name']}: {received:,}/{asset['size']:,} bytes",
              end="", flush=True, file=sys.stderr)
  if received != asset["size"] or digest.hexdigest() != asset["sha256"]:
    raise ValueError("Downloaded size or SHA256 differs from the manifest")


def download(asset, destination, attempts=3, *, progress=True):
  if matches(destination, asset):
    print(f"Already verified: {destination}")
    return
  if destination.exists() or destination.is_symlink():
    raise ValueError(f"Existing file differs: {destination}. Move it aside and retry.")
  destination.parent.mkdir(parents=True, exist_ok=True)

  for attempt in range(1, attempts + 1):
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output:
      temporary = Path(output.name)
      try:
        try:
          fetch(asset["url"], output, asset, progress=progress)
        finally:
          if progress:
            print(file=sys.stderr)
      except (OSError, ValueError, http.client.HTTPException) as error:
        if isinstance(error, HTTPError) and 400 <= error.code < 500 and error.code not in {408, 429}:
          raise
        if attempt == attempts:
          raise
        print(f"Attempt {attempt}/{attempts} failed for {asset['name']}: {error}. Retrying.",
              file=sys.stderr)
      else:
        output.close()
        try:
          os.link(temporary, destination)
        except FileExistsError:
          if not matches(destination, asset):
            raise ValueError(f"A different file appeared at {destination}. Move it aside and retry.")
        print(f"Verified: {destination}")
        return
      finally:
        temporary.unlink(missing_ok=True)
    time.sleep(2 ** (attempt - 1))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  select = parser.add_mutually_exclusive_group(required=True)
  select.add_argument("--list", action="store_true")
  select.add_argument("--model", metavar="ID")
  select.add_argument("--all", action="store_true", help="Select each task's pinned default.")
  parser.add_argument("--version", help="Select an exact version with --model.")
  parser.add_argument("--verify-local", action="store_true", help="Check local files without downloading.")
  args = parser.parse_args()
  if args.version and not args.model:
    parser.error("--version requires --model")
  if args.verify_local and args.list:
    parser.error("--verify-local requires --model or --all")

  try:
    models = read_manifest()["models"]
    if args.list:
      for name, model in models.items():
        for version, entry in model["versions"].items():
          default = " (default)" if version == model["default_version"] else ""
          kinds = ", ".join(dict.fromkeys(asset["kind"] for asset in entry["assets"]))
          print(f"{name:16} {version:10} {entry['status']}{default}  {kinds}")
      return 0
    if args.model:
      if args.model not in models:
        parser.error(f"Unknown model {args.model!r}. Use --list.")
      model = models[args.model]
      version = args.version or model["default_version"]
      if version not in model["versions"]:
        parser.error(f"No indexed version {version!r} for {args.model}. Use --list.")
      selected = [(args.model, version, model["versions"][version])]
    else:
      selected = [(name, model["default_version"], model["versions"][model["default_version"]])
                  for name, model in models.items() if model["default_version"]]
      if not selected:
        parser.error("No default versions in the manifest.")

    failed = False
    for name, version, entry in selected:
      for asset in entry["assets"]:
        try:
          path = asset_path(asset["path"])
          if args.verify_local:
            if not matches(path, asset):
              raise ValueError(f"Missing file or size/SHA256 mismatch: {path}")
            print(f"Verified: {asset['path']}")
          elif entry["status"] == "pending":
            if not matches(path, asset):
              raise ValueError(f"Release pending and no verified file at {path}. See pretrained/README.md.")
            print(f"Verified local archive (Release pending): {asset['path']}")
          else:
            download(asset, path)
        except (OSError, ValueError, http.client.HTTPException) as error:
          print(f"{name} {version}: {asset['name']}: {error}", file=sys.stderr)
          failed = True
    return int(failed)
  except (OSError, ValueError, KeyError, TypeError) as error:
    parser.exit(1, f"Model manifest error: {error}\n")


if __name__ == "__main__":
  sys.exit(main())
