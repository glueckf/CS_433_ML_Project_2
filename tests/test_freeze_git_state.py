"""``git_state()`` must not stop ``make reproduce`` when git is missing.

Graders may run the code from a zip of the repository, without a .git folder
or even without git installed.
"""

import shutil
import subprocess

import pytest

from scripts import freeze_final_strategy

NO_GIT = {"git_commit": None, "code_differs_from_commit": None}


def test_git_state_without_a_repository(tmp_path, monkeypatch) -> None:
    # tmp_path has no .git folder, like an unpacked zip.
    monkeypatch.setattr(freeze_final_strategy, "ROOT", tmp_path)
    assert freeze_final_strategy.git_state() == NO_GIT


def test_git_state_without_git_installed(monkeypatch) -> None:
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing_git)
    assert freeze_final_strategy.git_state() == NO_GIT


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_state_ignores_an_outer_repository(tmp_path, monkeypatch) -> None:
    # A zip unpacked inside another repository must not take its commit.
    outer = tmp_path / "outer"
    inner = outer / "project"
    inner.mkdir(parents=True)
    git = ["git", "-C", str(outer), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    monkeypatch.setattr(freeze_final_strategy, "ROOT", inner)
    assert freeze_final_strategy.git_state() == NO_GIT
