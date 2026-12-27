"""The code zip and the notebook, checked without touching Kaggle."""

import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from modelhandoff import environment, package

ROOT = Path(__file__).parent.parent


def test_only_code_and_settings_are_packed():
    assert package.wanted("src/modelhandoff/run.py")
    assert package.wanted("configs/banking77.yaml")
    for name in ("data/raw/train.csv", "results/banking77/runs/a-s0.json", ".env", "configs/.env",
                 "src/modelhandoff/model.safetensors", ".claude/settings.json", "docs/PRD.md"):
        assert not package.wanted(name)


@pytest.mark.parametrize("secret", [
    "ghp_" + "a1" * 18, "github_pat_" + "a1" * 20, "hf_" + "aB" * 17, "KGAT_" + "a1" * 16,
    'api_key = "' + "a1" * 16 + '"', "AKIA" + "ABCD" * 4,
])
def test_secrets_stop_the_zip(tmp_path, secret):
    with pytest.raises(SystemExit, match="may contain a secret"):
        package.write_zip({"src/modelhandoff/x.py": f"x = 1\n{secret}\n"}, "abc", tmp_path / "x.zip")
    assert not (tmp_path / "x.zip").exists()


def test_zip_runs_on_its_own(tmp_path):
    """Unpack the current files somewhere else, as Kaggle would, and start the program there."""
    files = {str(p.relative_to(ROOT)): p.read_text()
             for place in ("src/modelhandoff", "configs") for p in (ROOT / place).iterdir()
             if package.wanted(str(p.relative_to(ROOT)))}
    files["pyproject.toml"] = (ROOT / "pyproject.toml").read_text()
    package.write_zip(files, "abc123", tmp_path / "code.zip")
    zipfile.ZipFile(tmp_path / "code.zip").extractall(tmp_path / "code")
    show = "from modelhandoff import run; print(run.ROOT, run.code_version(), len(run.environment.pinned()))"
    out = subprocess.run([sys.executable, "-c", show], cwd=tmp_path, capture_output=True, text=True,
                         check=True, env={"PYTHONPATH": str(tmp_path / "code/src")}).stdout
    assert out.split() == [str((tmp_path / "code").resolve()), "abc123", "7"]


def code_cells(name):
    notebook = json.loads((ROOT / f"notebooks/{name}.ipynb").read_text())
    assert all(not c.get("outputs") for c in notebook["cells"])
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


@pytest.fixture
def cells():
    return code_cells("kaggle_banking77")


@pytest.fixture
def clinc_cells():
    return code_cells("kaggle_clinc150")


def test_the_clinc150_notebook_is_set_to_run_everything(clinc_cells):
    names = {}
    exec(clinc_cells[0], names)
    assert (names["STAGE"], names["BACKUP"]) == ("all", "anishshirodkar/modelhandoff-clinc150-results")


def test_the_clinc150_notebook_is_safe_and_compiles(clinc_cells):
    text = "\n".join(clinc_cells)
    assert not package.SECRETS.search(text) and not re.search(r"github\.com|git clone", text)
    assert 'os.environ["DISABLE_KAGGLE_CACHE"] = "true"' in clinc_cells[1]
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in clinc_cells[1]
    for cell in clinc_cells:
        compile(cell, "cell", "exec")


@pytest.mark.parametrize("stage, extra", [
    ("check", ["--create-backup"]), ("compare", []), ("record", []), ("train", []), ("rehearse", []), ("all", []),
])
def test_the_clinc150_notebook_checks_versions_then_runs_one_stage(clinc_cells, stage, extra):
    calls = []
    names = {"call": lambda *a: calls.append(list(a)), "STAGE": stage, "BACKUP": "me/new"}
    for cell in clinc_cells[-2:]:
        exec(compile(cell, "cell", "exec"), names)
    assert calls == [["environment", "install"], ["owned", stage, "--backup", "me/new", *extra]]


@pytest.mark.parametrize("backup, reason", [
    ("YOUR-KAGGLE-USERNAME/x", "username"), ("me/modelhandoff-results", "milestone 1"),
])
def test_the_clinc150_notebook_refuses_a_wrong_backup(clinc_cells, backup, reason):
    with pytest.raises(AssertionError, match=reason):
        exec(compile(clinc_cells[1], "cell", "exec"), {"STAGE": "check", "BACKUP": backup})


def test_notebook_has_no_secrets(cells):
    assert not package.SECRETS.search("\n".join(cells))
    assert not re.search(r"github\.com|git clone", "\n".join(cells))


@pytest.mark.parametrize("stage, last_calls", [
    ("check", [["run", "--smoke", "--device", "cuda"]]),
    ("pilot", [["run", "prepare"], ["run", "pilot"]]),
    ("train-a", [["run", "prepare"], ["run", "train-a"]]),
    ("train-b", [["run", "prepare"], ["run", "train-b"]]),
])
def test_notebook_checks_the_machine_before_any_run(cells, stage, last_calls):
    """Run the last two cells with a fake `call` and look at the order."""
    calls = []
    names = {"call": lambda *a: calls.append(list(a)), "STAGE": stage, "BACKUP": "me/r", "TOP_SIZE": 1400}
    for cell in cells[-2:]:
        exec(compile(cell, "cell", "exec"), names)
    assert calls[0] == ["environment", "install"]
    assert calls[1][:4] == ["run", "check", "--backup", "me/r"]
    assert ("--create-backup" in calls[1]) == (stage == "check")
    assert [c[: len(want)] for c, want in zip(calls[2:], last_calls, strict=True)] == last_calls
    if stage == "train-b":
        assert calls[-1][-2:] == ["--top-size", "1400"]


def test_setup_cell_turns_off_kaggles_cache(cells):
    """It must be set before any project code runs, because that code inherits it."""
    setting = 'os.environ["DISABLE_KAGGLE_CACHE"] = "true"'
    setup = next(i for i, cell in enumerate(cells) if setting in cell)
    first_call = min(i for i, cell in enumerate(cells) if cell.count('call("'))
    assert setup < first_call


def test_all_notebook_cells_compile(cells):
    for cell in cells:
        compile(cell, "cell", "exec")


def test_install_replaces_only_what_differs(monkeypatch):
    pins = environment.pinned()
    monkeypatch.setattr(environment, "installed", lambda n: "1.0" if n == "numpy" else pins[n])
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda command, check: commands.append(command))
    environment.install()
    assert commands[0][-2:] == ["--no-deps", f"numpy=={pins['numpy']}"]


def test_install_never_replaces_torch(monkeypatch):
    monkeypatch.setattr(environment, "installed", lambda n: "9.9")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("installed something"))
    with pytest.raises(SystemExit, match="torch is 9.9"):
        environment.install()


def test_kaggle_is_not_mistaken_for_colab(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "x")
    assert environment.where() == "colab"
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    assert environment.where() == "kaggle"
