"""Backups, tested against a pretend Kaggle. Nothing is uploaded."""

import json
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from modelhandoff import backup, environment, run


class Missing(Exception):
    response = SimpleNamespace(status_code=404)


@pytest.fixture
def kaggle(tmp_path, monkeypatch):
    """Keeps the last upload in a folder. `failures` makes the next calls fail."""
    store = tmp_path / "kaggle"
    state = SimpleNamespace(store=store, failures=0, uploads=0)

    def maybe_fail():
        if state.failures:
            state.failures -= 1
            raise ConnectionError("network down")

    def upload(handle, folder):
        maybe_fail()
        shutil.rmtree(store, ignore_errors=True)
        shutil.copytree(folder, store)
        state.uploads += 1

    def download(handle, force_download):
        maybe_fail()
        if not store.exists():
            raise Missing("no such dataset")
        return str(store)

    monkeypatch.setitem(sys.modules, "kagglehub",
                        SimpleNamespace(dataset_upload=upload, dataset_download=download))
    return state


@pytest.fixture
def results(tmp_path):
    folder = tmp_path / "results"
    (folder / "runs").mkdir(parents=True)
    for i in range(70):  # more than the 50 files at which Kaggle changes the layout
        (folder / "runs" / f"r{i}.json").write_text(f'{{"run": {i}}}')
    (folder / "splits.json").write_text("{}")
    (folder / "half-written.tmp").write_text("{")
    return folder


def test_round_trip(kaggle, results, tmp_path):
    backup.save(results, "me/r", wait_seconds=0)
    assert [p.name for p in kaggle.store.iterdir()] == [backup.BUNDLE]
    new = tmp_path / "new"
    assert backup.restore(new, "me/r", may_be_new=False, wait_seconds=0) == 71
    assert (new / "runs/r69.json").read_text() == '{"run": 69}'
    assert not (new / "half-written.tmp").exists()
    assert backup.restore(new, "me/r", may_be_new=False, wait_seconds=0) == 0


def test_short_outage_is_retried(kaggle, results):
    kaggle.failures = 2
    backup.save(results, "me/r", wait_seconds=0)
    assert kaggle.uploads == 1


def test_long_outage_stops_the_run(kaggle, results):
    kaggle.failures = 6
    with pytest.raises(SystemExit, match="could not be backed up"):
        backup.save(results, "me/r", wait_seconds=0)


def test_missing_backup_is_an_error_unless_new(kaggle, tmp_path):
    assert backup.restore(tmp_path / "n", "me/r", may_be_new=True, wait_seconds=0) is None
    with pytest.raises(SystemExit, match="could not read the backup"):
        backup.restore(tmp_path / "n", "me/typo", may_be_new=False, attempts=2, wait_seconds=0)


def test_network_trouble_is_not_mistaken_for_a_new_backup(kaggle, tmp_path):
    kaggle.failures = 2
    with pytest.raises(SystemExit, match="could not read the backup"):
        backup.restore(tmp_path / "n", "me/r", may_be_new=True, attempts=2, wait_seconds=0)


def test_different_run_is_never_overwritten(kaggle, results):
    backup.save(results, "me/r", wait_seconds=0)
    (results / "runs/r3.json").write_text("changed")
    with pytest.raises(SystemExit, match="differs from the backup"):
        backup.restore(results, "me/r", may_be_new=False, wait_seconds=0)
    assert (results / "runs/r3.json").read_text() == "changed"


def test_unsafe_path_is_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / "bad.bundle", "w") as archive:
        archive.writestr("../outside.json", "{}")
    with pytest.raises(ValueError, match="Unsafe path"):
        backup.unpack(tmp_path / "bad.bundle", tmp_path / "results")
    assert not Path(tmp_path / "outside.json").exists()


def test_model_files_are_refused(kaggle, results):
    (results / "runs/model.safetensors").write_bytes(b"weights")
    with pytest.raises(SystemExit, match="don't belong"):
        backup.save(results, "me/r", wait_seconds=0)
    assert not kaggle.uploads


@pytest.fixture
def project(tmp_path):
    """A pretend repo with both experiments' real settings, and a bundle from each."""
    (tmp_path / "configs").mkdir()
    for name in ("banking77", "clinc150", "clinc150_prompts"):
        shutil.copy(backup.ROOT / "configs" / f"{name}.yaml", tmp_path / "configs")
    for name in ("banking77", "clinc150"):
        made_with = yaml.safe_load((tmp_path / "configs" / f"{name}.yaml").read_text())["data"]
        with zipfile.ZipFile(tmp_path / f"{name}.bundle", "w") as archive:
            archive.writestr("splits.json", json.dumps({"data": made_with}))
    return tmp_path


@pytest.mark.parametrize("name", ["banking77", "clinc150"])
def test_a_bundle_comes_home_to_its_own_experiment(project, name):
    assert backup.unpack_home(name, project / f"{name}.bundle", project) == 1
    assert [p.name for p in (project / "results").iterdir()] == [name]


@pytest.mark.parametrize("name, bundle, reason", [
    ("banking77", "clinc150", "not made by"), ("clinc150", "banking77", "not made by"),
    ("clinc150_prompts", "clinc150", "not an experiment"), ("../else", "clinc150", "not an experiment"),
])
def test_a_bundle_never_lands_in_another_experiment(project, name, bundle, reason):
    with pytest.raises(SystemExit, match=reason):
        backup.unpack_home(name, project / f"{bundle}.bundle", project)
    assert not (project / "results").exists()


def test_a_saved_answer_is_never_overwritten(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.bundle", "w") as archive:
        archive.writestr("answers/record/0000.json", "new")
    (tmp_path / "r/answers/record").mkdir(parents=True)
    (tmp_path / "r/answers/record/0000.json").write_text("old")
    with pytest.raises(SystemExit, match="differs from the backup"):
        backup.unpack(tmp_path / "a.bundle", tmp_path / "r")


@pytest.fixture
def ctx(results, config, monkeypatch):
    machine = {"platform": "kaggle", "packages": environment.pinned(), "gpus": ["Tesla T4"]}
    monkeypatch.setattr(environment, "describe", lambda: machine)
    monkeypatch.setattr(backup.time, "sleep", lambda seconds: None)
    shutil.rmtree(results / "runs")
    return run.Context(config, results, backup="me/r")


def test_check_creates_reads_and_updates_a_new_backup(kaggle, ctx):
    run.check(ctx, create_backup=True)
    assert kaggle.uploads == 2


def test_check_stops_if_only_the_first_upload_is_allowed(kaggle, ctx, monkeypatch):
    first = sys.modules["kagglehub"].dataset_upload

    def once(handle, folder):
        if kaggle.uploads:
            raise PermissionError("403")
        first(handle, folder)

    monkeypatch.setattr(sys.modules["kagglehub"], "dataset_upload", once)
    with pytest.raises(SystemExit, match="could not be backed up"):
        run.check(ctx, create_backup=True)


def test_later_stages_refuse_a_missing_backup(kaggle, ctx):
    with pytest.raises(SystemExit, match="could not read the backup"):
        run.check(ctx, create_backup=False)
