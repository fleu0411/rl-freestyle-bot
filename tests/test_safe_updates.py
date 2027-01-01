import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts import package_release
from scripts import update

ROOT = Path(__file__).resolve().parents[1]


def extract_release(path: Path, dest: Path) -> Path:
    with zipfile.ZipFile(path) as z:
        z.extractall(dest)
    return dest / "rl-freestyle-bot"


@pytest.fixture
def old(tmp_path):
    return extract_release_git(tmp_path / "old")


def extract_release_git(dest):
    dest.mkdir()
    archive = subprocess.check_output(["git", "archive", "v1.0.0"], cwd=ROOT)
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
    return dest


@pytest.fixture
def new(tmp_path):
    exe = tmp_path / "fake.exe"
    exe.write_bytes(b"new executable")
    package_release.package(exe, tmp_path / "new.zip")
    return extract_release(tmp_path / "new.zip", tmp_path / "new")


def contains_fixes(root):
    train = (root / "train.py").read_text(encoding="utf-8")
    assert "\nimport webbrowser\n" in train.split("def main()")[0]
    assert "def __getstate__" in (root / "src/metrics.py").read_text(encoding="utf-8")
    assert "import RocketSim as rsim" in (root / "src/env_builder.py").read_text(encoding="utf-8")
    compile((root / "scripts/dump_meshes.py").read_text(encoding="utf-8"), "dump_meshes.py", "exec")


@pytest.mark.parametrize("starting", ["git-old", "v1.0.1"])
def test_upgrade_contains_all_fixes(old, new, starting):
    if starting == "v1.0.1":
        shutil.rmtree(old)
        old.mkdir()
        archive = subprocess.check_output(["git", "archive", "v1.0.1"], cwd=ROOT)
        subprocess.run(["tar", "-x", "-C", str(old)], input=archive, check=True)
    update.install(old, new, "v" + (new / "VERSION").read_text().strip(), log=lambda _: None, stop=False)
    contains_fixes(old)
    assert (old / "VERSION").read_text().strip() == (new / "VERSION").read_text().strip()


def test_newer_install_is_never_downgraded(old, new, monkeypatch):
    update.install(old, new, "v" + (new / "VERSION").read_text().strip(), log=lambda _: None, stop=False)
    (old / "VERSION").write_text("9.0.0\n")
    (old / "train.py").write_text("# newer local training code\n")
    before = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}

    def fail(*args, **kwargs):
        pytest.fail("Training must not be stopped for a downgrade")

    monkeypatch.setattr(update.rt, "stop_training", fail)
    messages = []
    assert update.install(old, new, "v1.0.2", log=messages.append) is False
    assert any("newer" in m for m in messages)
    after = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    assert before == after


def test_local_code_changes_are_preserved(old, new, monkeypatch):
    custom = "# custom local fix\n" + (old / "train.py").read_text()
    (old / "train.py").write_text(custom)
    update.install(old, new, "v" + (new / "VERSION").read_text().strip(), log=lambda _: None, stop=False)
    assert (old / "train.py").read_text() == custom
    assert (old / "data/update_conflicts/train.py").read_bytes() == (new / "train.py").read_bytes()

    def fail(*args, **kwargs):
        pytest.fail("An up-to-date installation must not stop training")

    monkeypatch.setattr(update.rt, "stop_training", fail)
    assert update.install(old, new, "v1.0.2", log=lambda _: None) is False
    assert (old / "train.py").read_text() == custom
