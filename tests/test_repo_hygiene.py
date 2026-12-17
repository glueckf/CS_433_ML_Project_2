"""Mechanical checks that keep the shared repository healthy.

These run on every pull request and catch the mistakes that are easy to make
without noticing and annoying to undo later:

* mlproject.config and data/MANIFEST.sha256 agree on which data files exist
* no notebook is committed with outputs (the nbstripout hook prevents this;
  this test catches anyone who skipped ``make setup``)
* no oversized file has been committed

The data itself is not in git, so whether your local copy is intact is checked
by ``make check-data`` rather than here.
"""

import json
import subprocess
from pathlib import Path

import pytest

from mlproject import config

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "MANIFEST.sha256"
MAX_FILE_BYTES = 5_000_000


def git_ls_files(*args: str) -> list[str]:
    """Return the output lines of ``git ls-files`` with the given arguments.

    Without git, for example in a zip of the repository, this returns nothing,
    so the git checks below are skipped instead of failing.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    return result.stdout.splitlines()


def test_config_matches_manifest() -> None:
    """Every data file in the config is in the manifest, and vice versa."""
    in_manifest = {
        line.split(maxsplit=1)[1].lstrip("*")
        for line in MANIFEST.read_text().splitlines()
        if line.strip()
    }
    in_config = {path.name for path in config.RAW_DATA_FILES}
    assert in_config == in_manifest, (
        "mlproject/config.py (RAW_DATA_FILES) and data/MANIFEST.sha256 disagree: "
        f"only in config {sorted(in_config - in_manifest)}, "
        f"only in manifest {sorted(in_manifest - in_config)}."
    )


@pytest.mark.parametrize("path", git_ls_files("--cached", "*.ipynb"))
def test_notebook_has_no_outputs(path: str) -> None:
    """Notebooks are committed without outputs, so diffs stay reviewable.

    This reads the version in the git index, not the working copy: outputs in
    your local notebook are fine, as long as they are not what gets committed.
    """
    staged = subprocess.run(
        ["git", "show", f":{path}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    document = json.loads(staged)
    with_outputs = [
        index
        for index, cell in enumerate(document.get("cells", []))
        if cell.get("cell_type") == "code"
        and (cell.get("outputs") or cell.get("execution_count") is not None)
    ]
    assert not with_outputs, (
        f"{path} was committed with outputs in cells {with_outputs}. Run "
        f"`nbstripout {path}` and commit again, and run `make setup` so the git "
        "hook does this for you on every commit."
    )


@pytest.mark.parametrize(
    "path", git_ls_files("--cached", "--others", "--exclude-standard")
)
def test_no_oversized_files(path: str) -> None:
    """Large files bloat the history for everyone and are hard to remove."""
    file = ROOT / path
    if not file.is_file():
        pytest.skip("deleted in the working tree")
    size = file.stat().st_size
    assert size <= MAX_FILE_BYTES, (
        f"{path} is {size / 1e6:.1f} MB; the limit is "
        f"{MAX_FILE_BYTES / 1e6:.0f} MB. Keep data and generated files out of git."
    )
