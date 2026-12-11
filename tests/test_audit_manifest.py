"""Tests for rcaground.audit.manifest (git info and ManifestWriter)."""

from __future__ import annotations

import re
from pathlib import Path

from rcaground.audit.manifest import ManifestWriter, get_git_info

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_get_git_info_in_git_repo():
    """Inside a git repo, get_git_info returns a 40-char SHA and a branch name."""
    commit, branch = get_git_info(cwd=REPO_ROOT)
    assert re.fullmatch(r"[0-9a-f]{40}", commit), f"Unexpected commit SHA: {commit!r}"
    assert branch and branch != "unknown"


def test_get_git_info_outside_git_repo(tmp_path, monkeypatch):
    """Outside a git repo, get_git_info falls back to ('unknown', 'unknown')."""
    monkeypatch.chdir(tmp_path)
    assert get_git_info() == ("unknown", "unknown")
    assert get_git_info(cwd=tmp_path) == ("unknown", "unknown")


def test_manifest_writer_round_trip(tmp_path):
    """ManifestWriter records git info, hashes, and validates cleanly."""
    dataset_file = tmp_path / "dataset.csv"
    taxonomy_file = tmp_path / "taxonomy.yaml"
    dataset_file.write_text("col\n1\n")
    taxonomy_file.write_text("faults: []\n")

    writer = ManifestWriter(tmp_path / "manifest.json")
    written = writer.write(
        dataset_path=dataset_file,
        taxonomy_path=taxonomy_file,
        prompt_hashes={"rca": "abc123"},
        model_digests=["ollama:llama3.1"],
        seeds={"global": 42},
        timestamp=1700000000.0,
    )

    loaded = writer.read()
    assert loaded == written
    is_valid, msg = writer.validate()
    assert is_valid, msg
