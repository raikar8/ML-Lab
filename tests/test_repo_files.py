"""Guard against content being silently left out of the repository (e.g. by a broad .gitignore pattern)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MUST_SHIP = ["content", "mlprep", "app_pages", "solutions", "exercises", "tests", "tiny_tf", "tiny_rl", "gpu", "cpp",
             "capstone", "notebooks", "tools", "docs"]


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="not a git checkout")
def test_no_app_file_is_gitignored():
    files = [str(p.relative_to(ROOT)) for d in MUST_SHIP for p in (ROOT / d).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    out = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(files), text=True, encoding="utf-8",
                         capture_output=True, cwd=ROOT).stdout.split()
    assert out == [], f"these app files are ignored by .gitignore and would not be pushed: {out[:10]}"
