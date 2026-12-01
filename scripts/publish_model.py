"""Implementation of publish_model.sh. Run with Python 3.11 or later."""

import argparse
from datetime import date
import fcntl
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

from download_models import MANIFEST, ROOT, asset_path, download, matches, read_manifest, sha256

EXTENSIONS = {
  "checkpoint": {".pt", ".pth", ".ckpt"},
  "torchscript": {".pt", ".pth", ".torchscript", ".jit"},
  "onnx": {".onnx"},
  "config": {".yaml", ".yml", ".json"},
}
NAME = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*")
COMMIT = re.compile(r"[0-9a-f]{40}")
VERSION = re.compile(r"v\d+\.\d+\.\d+")


def run(*command, capture=False):
  try:
    result = subprocess.run(
      command, cwd=ROOT, check=True, capture_output=capture,
      env={**os.environ, "GH_PROMPT_DISABLED": "1", "GH_PAGER": "cat"},
    )
  except subprocess.CalledProcessError as error:
    detail = error.stderr.decode(errors="replace").strip() if error.stderr else ""
    raise ValueError(f"{shlex.join(command[:3])} failed (exit {error.returncode}). {detail}") from error
  return result.stdout if capture else None


def retry_read(operation):
  for attempt in range(1, 4):
    try:
      return operation()
    except ValueError as error:
      if attempt == 3:
        raise
      print(f"Verification attempt {attempt}/3 failed: {error}. Retrying.", file=sys.stderr)
      time.sleep(attempt)


def api(endpoint, *args):
  def request():
    return json.loads(run("gh", "api", "--hostname", "github.com", endpoint, *args, capture=True))

  if "-X" in args:
    return request()
  return retry_read(request)


def find_release(repo, tag):
  pages = api(f"repos/{repo}/releases?per_page=100", "--paginate", "--slurp")
  found = [release for page in pages for release in page if release["tag_name"] == tag]
  if len(found) > 1:
    raise ValueError(f"Multiple Releases use {tag}. Inspect GitHub Releases before proceeding.")
  return found[0] if found else None


def plan(args, model, previous, directory):
  tag = f"models-{args.model}-{args.version}"
  work = []
  for kind in EXTENSIONS:
    sources = args.config if kind == "config" else [getattr(args, kind)]
    for source in filter(None, sources):
      source = source.resolve()
      if (not source.is_file() or source.suffix not in EXTENSIONS[kind]
          or not NAME.fullmatch(source.name)):
        raise ValueError(f"Invalid {kind} file: {source}")
      size = source.stat().st_size
      if not 0 < size < 2 * 1024 ** 3:
        raise ValueError(f"{source} must be nonempty and smaller than 2 GiB")
      name = f"{args.model}-{args.version}-{kind}"
      if kind == "config":
        name += f"-{source.name}"
        relative = directory / "params" / source.name
      elif kind == "checkpoint":
        name += source.suffix
        relative = directory / source.name
      else:
        name += source.suffix
        policy_name = f"policy{source.suffix}" if kind == "onnx" else "policy.pt"
        relative = directory / "exported" / policy_name
      asset_path(relative)
      work.append((source, dict(kind=kind, name=name, path=relative.as_posix(),
                                size=size, sha256=sha256(source))))

  assets = [asset for _, asset in work]
  if len({asset["name"] for asset in assets}) != len(assets):
    raise ValueError("Attachment names must be unique")
  if len(assets) > 1000:
    raise ValueError("GitHub Releases accept up to 1000 attachments")
  if previous:
    expected = {item["name"]: {key: value for key, value in item.items() if key != "url"}
                for item in previous["assets"]}
    if expected != {item["name"]: item for item in assets}:
      raise ValueError("Inputs differ from the indexed version. Supply the indexed files or choose a new version.")

  iteration = args.iteration
  if iteration is None:
    match = re.fullmatch(r"model_(\d+)", args.checkpoint.stem)
    iteration = int(match[1]) if match else None
  entry = dict(previous or {}, status="pending", tag=tag, iteration=iteration,
               assets=assets, directory=directory.as_posix())
  for field in ("iteration", "training_date", "training_commit", "compatible_commit", "results"):
    value = getattr(args, field)
    if value is not None or field not in entry:
      entry[field] = value
  if previous and args.iteration is None:
    entry["iteration"] = previous["iteration"]
  if args.notes:
    entry["notes"] = args.notes.read_text(encoding="utf-8").strip()
  checkpoint = assets[0]["path"]
  if not previous:
    entry["play_command"] = model["play"].format(checkpoint=shlex.quote(checkpoint))
  return entry, work


def release_notes(model, version, entry):
  lines = [
    f"# {model['task']} {version}", "",
    f"- Training iteration: {entry['iteration'] if entry['iteration'] is not None else 'Unknown'}",
    f"- Training date: {entry['training_date'] or 'Unknown'}",
    f"- Training commit: {entry['training_commit'] or 'Unknown'}",
    f"- Compatible code commit: {entry['compatible_commit'] or 'Unknown'}",
    f"- Results and conditions: {entry['results'] or 'Unrecorded'}", "",
    "| Model type | Attachment | Bytes | SHA256 |", "| --- | --- | ---: | --- |",
  ]
  for asset in entry["assets"]:
    lines.append(f"| {asset['kind']} | `{asset['name']}` | {asset['size']} | `{asset['sha256']}` |")
  lines.extend(["", "```bash", entry["play_command"], "```"])
  if entry.get("notes"):
    lines.extend(["", entry["notes"]])
  return "\n".join(lines) + "\n"


def checked_assets(repo, release, entry):
  pages = api(f"repos/{repo}/releases/{release['id']}/assets?per_page=100", "--paginate", "--slurp")
  uploaded = {asset["name"]: asset for page in pages for asset in page}
  if uploaded.keys() != {asset["name"] for asset in entry["assets"]}:
    raise ValueError("Remote attachment list differs from the planned Release.")
  for asset in entry["assets"]:
    remote = uploaded[asset["name"]]
    if remote["state"] != "uploaded" or remote["size"] != asset["size"]:
      raise ValueError(f"Incomplete remote attachment: {asset['name']}")
    if remote.get("digest") and remote["digest"] != f"sha256:{asset['sha256']}":
      raise ValueError(f"Remote digest differs: {asset['name']}")
  return uploaded


def create_draft(repo, title, entry, work, notes, stage, target):
  notes_path = stage / "release-notes.md"
  notes_path.write_text(notes, encoding="utf-8")
  attachments = []
  for source, asset in work:
    staged = stage / asset["name"]
    shutil.copyfile(source, staged)
    if not matches(staged, asset):
      raise ValueError(f"Source changed while staging: {source}")
    attachments.append(str(staged))
  run("gh", "release", "create", entry["tag"], "--repo", f"github.com/{repo}", "--draft",
      "--latest=false", "--target", target, "--title", title,
      "--notes-file", str(notes_path), *attachments)


def verify_draft(repo, tag, assets, stage):
  patterns = [arg for asset in assets for arg in ("--pattern", asset["name"])]

  def verify():
    with TemporaryDirectory(dir=stage) as temporary:
      run("gh", "release", "download", tag, "--repo", f"github.com/{repo}",
          "--dir", temporary, *patterns)
      for asset in assets:
        if not matches(Path(temporary) / asset["name"], asset):
          raise ValueError(f"Draft download SHA256 mismatch: {asset['name']}")
        print(f"Verified draft asset: {asset['name']}", flush=True)

  retry_read(verify)


def publish(args, repo, model, entry, work, notes, stage):
  tag = entry["tag"]
  if not shutil.which("gh"):
    raise ValueError("GitHub CLI (gh) is required. Install it and authenticate with gh auth login.")
  run("gh", "auth", "status", "--hostname", "github.com", capture=True)
  remote = api(f"repos/{repo}")
  if remote["full_name"].lower() != repo.lower() or remote["private"]:
    raise ValueError(f"Expected the public repository {repo}.")
  if not args.verify_existing and not remote.get("permissions", {}).get("push"):
    raise ValueError(f"GitHub credentials need write access to {repo}.")
  existing = find_release(repo, tag)

  if args.verify_existing:
    if not existing or existing["draft"]:
      raise ValueError(f"{tag} must already be published for --verify-existing.")
    if existing["body"].rstrip() != notes.rstrip():
      raise ValueError("Published Release notes differ. Supply the original publication metadata.")
    release = existing
  else:
    if args.resume_draft:
      draft = existing
    else:
      if existing:
        raise ValueError(f"{tag} already exists. Use --resume-draft for its draft, "
                         "--verify-existing for its published Release, or choose a new version.")
      refs = api(f"repos/{repo}/git/matching-refs/tags/{tag}")
      if any(item["ref"] == f"refs/tags/{tag}" for item in refs):
        raise ValueError(f"Remote tag {tag} already exists. Choose a new version.")
      target = entry["compatible_commit"] or remote["default_branch"]
      target = api(f"repos/{repo}/commits/{target}")["sha"]
      create_draft(repo, f"{model['task']} {args.version}", entry, work, notes, stage, target)
      draft = find_release(repo, tag)
    if not draft or not draft["draft"] or draft["body"].rstrip() != notes.rstrip():
      raise ValueError(f"Expected draft {tag} with the planned notes.")
    checked_assets(repo, draft, entry)
    verify_draft(repo, tag, entry["assets"], stage)
    release = api(f"repos/{repo}/releases/{draft['id']}", "-X", "PATCH", "-F", "draft=false",
                  "-f", "make_latest=false")

  if release["draft"] or release["tag_name"] != tag:
    raise ValueError(f"Expected published Release {tag}.")
  uploaded = checked_assets(repo, release, entry)
  for asset in entry["assets"]:
    url = uploaded[asset["name"]]["browser_download_url"]
    expected = f"https://github.com/{repo}/releases/download/{tag}/{asset['name']}"
    if url != expected:
      raise ValueError(f"Unexpected public download URL: {url}")
    with TemporaryDirectory(dir=stage) as temporary:
      download({**asset, "url": url}, Path(temporary) / asset["name"], progress=False)
    asset["url"] = url
    print(f"Verified public download: {asset['name']}", flush=True)
  entry["status"] = "published"


def save_manifest(manifest):
  with NamedTemporaryFile(dir=MANIFEST.parent, suffix=".tmp", mode="w", encoding="utf-8",
                          delete=False) as output:
    path = Path(output.name)
    try:
      json.dump(manifest, output, indent=2, ensure_ascii=False)
      output.write("\n")
      output.close()
      path.chmod(MANIFEST.stat().st_mode & 0o777)
      path.replace(MANIFEST)
    finally:
      path.unlink(missing_ok=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", required=True)
  parser.add_argument("--version", required=True)
  parser.add_argument("--checkpoint", required=True, type=Path)
  parser.add_argument("--onnx", type=Path)
  parser.add_argument("--torchscript", type=Path)
  parser.add_argument("--config", type=Path, action="append", default=[])
  parser.add_argument("--iteration", type=int)
  parser.add_argument("--training-date", type=date.fromisoformat)
  parser.add_argument("--training-commit")
  parser.add_argument("--compatible-commit")
  parser.add_argument("--results", help="Recorded results and conditions")
  parser.add_argument("--notes", type=Path, help="Additional Markdown notes file")
  parser.add_argument("--set-default", action="store_true", help="Pin this version as the task default")
  actions = parser.add_mutually_exclusive_group()
  actions.add_argument("--dry-run", action="store_true")
  actions.add_argument("--verify-existing", action="store_true",
                       help="Verify an already published Release and recover its manifest entry")
  actions.add_argument("--resume-draft", action="store_true",
                       help="Verify and publish an existing draft with all planned attachments")
  args = parser.parse_args()
  if not VERSION.fullmatch(args.version):
    parser.error("--version must be vMAJOR.MINOR.PATCH")
  if args.iteration is not None and args.iteration < 0:
    parser.error("--iteration must be nonnegative")
  for commit in (args.training_commit, args.compatible_commit):
    if commit and not COMMIT.fullmatch(commit):
      parser.error("Provide full 40-character commit SHAs")
  if args.training_date:
    args.training_date = args.training_date.isoformat()

  tag = f"models-{args.model}-{args.version}"
  try:
    # Serialize manifest reads and updates within this worktree.
    lock = os.open(MANIFEST.parent, os.O_RDONLY)
    try:
      fcntl.flock(lock, fcntl.LOCK_EX)
      manifest = read_manifest()
      repo = manifest["repository"]
      origin = run("git", "remote", "get-url", "origin", capture=True).decode().strip()
      origins = {f"https://github.com/{repo}", f"git@github.com:{repo}", f"ssh://git@github.com/{repo}"}
      if origin.removesuffix(".git").lower() not in {url.lower() for url in origins}:
        raise ValueError(f"origin must point to {repo}")
      if args.model not in manifest["models"]:
        parser.error(f"Unknown model {args.model!r}. See pretrained/manifest.json.")
      model = manifest["models"][args.model]
      previous = model["versions"].get(args.version)
      if previous and previous["status"] == "published" and not args.verify_existing:
        raise ValueError(f"{tag} is already published. Choose a new version.")
      directory = Path(previous["directory"] if previous else f"{model['directory']}/{args.version}")
      entry, work = plan(args, model, previous, directory)
      notes = release_notes(model, args.version, entry)
      if args.dry_run:
        print(f"Dry run: {repo} / {tag}\n{notes}", end="")
        for source, asset in work:
          print(f"{source} -> {asset['path']}")
        return 0
      with TemporaryDirectory(prefix="dog-mjlab-release-") as temporary:
        publish(args, repo, model, entry, work, notes, Path(temporary))
      model["versions"][args.version] = entry
      if args.set_default:
        model["default_version"] = args.version
      save_manifest(manifest)
    finally:
      os.close(lock)
  except (OSError, ValueError, KeyError, http.client.HTTPException) as error:
    parser.exit(1, f"Publication failed for {tag}: {error}\n"
                   "Local source files are intact. Inspect GitHub Releases before retrying.\n")
  print(f"Review and submit {MANIFEST.relative_to(ROOT)} after verification.")


if __name__ == "__main__":
  sys.exit(main())
