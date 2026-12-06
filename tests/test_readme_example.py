"""Verify that the 'Use as a library' example in README.md runs against fixtures."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_library_example(readme_text: str) -> str:
    match = re.search(
        r"## Use as a library.*?```python\n(.*?)```",
        readme_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Could not find a Python code block under '## Use as a library' in README.md"
    return match.group(1)


def test_readme_library_example(monkeypatch):
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    code = _extract_library_example(readme)

    monkeypatch.chdir(REPO_ROOT)
    namespace: dict = {}
    exec(compile(code, "README.md", "exec"), namespace)

    assert namespace["pack"].items, "Expected EvidencePack to contain ranked items"
    assert namespace["stage1_ok"] is True, f"Stage 1 failed: {namespace.get('reason')}"
