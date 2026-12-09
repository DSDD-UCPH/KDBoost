"""Audit the public copy against its source/result allowlists; no network access."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
IGNORE = {
    ".git",
    "development",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "dist",
    ".venv",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release_files():
    """Skip private development and Git internals before traversing files."""
    for directory, folders, files in os.walk(ROOT):
        folders[:] = [name for name in folders if name not in IGNORE]
        for name in files:
            yield Path(directory) / name


def audit():
    errors = []
    manifest = json.loads((ROOT / "release_manifest.json").read_text())
    allowed = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    expected = set(allowed) | {"release_manifest.json"}
    patterns = [
        re.compile(r'/(?:Users|home)/[^\s"\']+'),
        re.compile("/" + r'opt/miniconda[^\s"\']*'),
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
        re.compile(r"\bAKIA[A-Z0-9]{16}\b"),
        re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    ]
    actual = set()
    for path in release_files():
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if path.is_symlink():
            errors.append(f"Symlink is not a release input: {relative}")
        if any(part in IGNORE or part.endswith(".egg-info") for part in relative.parts):
            continue
        if relative.parts[:2] in [("paper", "output"), ("paper", "assets")]:
            continue
        name = relative.as_posix()
        actual.add(name)
        if name not in expected:
            errors.append(f"Unexpected release file: {name}")
            continue
        if name in allowed and digest(path) != allowed[name]:
            errors.append(f"Changed release input: {name}")
        if relative.parts[:2] == ("docs", "figures") and path.suffix == ".png":
            continue
        try:
            content = path.read_text()
        except UnicodeDecodeError:
            errors.append(f"Unexpected binary input: {name}")
            continue
        if any(pattern.search(content) for pattern in patterns):
            errors.append(f"Possible private path/secret: {name}")
    errors.extend(f"Missing release input: {name}" for name in sorted(expected - actual))
    result_manifest = json.loads((ROOT / "paper/results/manifest.json").read_text())
    for entry in result_manifest["files"]:
        path = ROOT / "paper/results" / entry["path"]
        if path.suffix not in {".csv", ".json"}:
            errors.append(f"Unexpected result format: {entry['path']}")
        if path.is_file() and digest(path) != entry["sha256"]:
            errors.append(f"Changed paper value file: {entry['path']}")
    if errors:
        raise RuntimeError("\n".join(errors))
    print(
        f"Audit passed: {len(allowed)} allowlisted files; "
        f"{len(result_manifest['files'])} paper-value files; no raw datasets or assets."
    )
    return allowed


if __name__ == "__main__":
    try:
        audit()
    except (RuntimeError, ValueError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
