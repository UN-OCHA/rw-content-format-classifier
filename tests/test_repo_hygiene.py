"""The repo must stay self-contained: no personal paths and no references to other local projects."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# Built from pieces so that this file does not match itself.
FORBIDDEN = [
    "jon" + "athan",
    "/Us" + "ers/",
    "rw-visual" + "-classifier",
    "rw-title" + "-classifier",
]
MAX_BYTES = 50_000_000


def candidate_files() -> list[Path]:
    """Files git would track: tracked, plus untracked and not ignored."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")
    return [REPO / line for line in out.splitlines() if line and (REPO / line).is_file()]


def test_no_private_paths_or_sibling_repo_names():
    hits = []
    for path in candidate_files():
        if path.stat().st_size > MAX_BYTES:
            continue
        data = path.read_bytes().lower()  # text and binary files alike (the ONNX graph can hold paths)
        hits += [f"{path.relative_to(REPO)}: {word}" for word in FORBIDDEN if word.lower().encode() in data]
    assert not hits, "\n".join(hits)
