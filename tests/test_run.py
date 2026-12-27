"""Walk through the real stages with made-up questions, made-up labels and a fake model.

Nothing here reads the real test set or trains anything.
"""

import copy
import csv
import json
import random
import string
from types import SimpleNamespace

import pytest

from modelhandoff import backup, data, environment, run, train

T4 = {
    "platform": "kaggle", "python": "3.13.0", "packages": environment.pinned(),
    "gpus": ["Tesla T4"], "cuda": "13.0", "cudnn": 1, "machine": "x86_64",
}


def write_made_up_data(folder, intents):
    """40 training and 5 test questions per intent, all random letters. Returns the truth."""
    rng = random.Random(0)
    folder.mkdir()
    truth, settings = {}, {"base_url": "unused"}
    for name, per_intent in (("train", 40), ("test", 5)):
        rows = [[" ".join("".join(rng.choices(string.ascii_lowercase, k=7)) for _ in range(4)), intent]
                for intent in intents for _ in range(per_intent)]
        truth |= dict(rows)
        with (folder / f"{name}.csv").open("w", newline="") as f:
            csv.writer(f).writerows([["text", "category"], *rows])
        settings[f"{name}_sha256"] = data.sha256((folder / f"{name}.csv").read_bytes())
    return truth, settings


@pytest.fixture
def ctx(tmp_path, monkeypatch, config, train_intents):
    """A fake model that is right 80% of the time."""
    truth, settings = write_made_up_data(tmp_path / "raw", train_intents)

    def fake_predict(model, tokenizer, texts, labels, max_tokens, device):
        rng = random.Random(0)
        return [truth[t] if rng.random() < 0.8 else rng.choice(labels) for t in texts]

    fake = SimpleNamespace(model=None, steps=1, skipped_steps=0, seconds=0.0, first_loss=1.0, last_loss=0.5, diverged=False)
    monkeypatch.setattr(train, "train", lambda *args: fake)
    monkeypatch.setattr(train, "predict", fake_predict)
    monkeypatch.setattr(train, "load_tokenizer", lambda model: None)
    monkeypatch.setattr(run, "code_version", lambda: "test")
    monkeypatch.setattr(environment, "describe", lambda: copy.deepcopy(T4))

    small = copy.deepcopy(config)
    small["data"] |= settings
    small["experiment"]["top_size"] = 100
    small["pilot"]["b_size"] = 49
    return run.Context(small, tmp_path / "results", tmp_path / "raw")


@pytest.fixture(scope="session")
def train_intents(train):
    return sorted({e.label for e in train})


@pytest.fixture
def after_a(ctx):
    run.prepare(ctx)
    run.pilot(ctx)
    run.train_a(ctx)
    return ctx


@pytest.fixture
def trained(after_a):
    run.train_b(after_a, 100, None)
    return after_a


def runs(ctx):
    return sorted((ctx.results / "runs").glob("*.json"))


def edit(path, change):
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record))


def test_whole_path_and_test_lock(ctx, monkeypatch):
    opened = []
    real_load = data.load_test_labels
    monkeypatch.setattr(data, "load_test_labels", lambda *a: opened.append(1) or real_load(*a))

    run.prepare(ctx)
    run.pilot(ctx)
    run.train_a(ctx)
    run.train_b(ctx, 100, None)
    with pytest.raises(SystemExit, match="Run `freeze` first"):
        run.score_test(ctx)
    with pytest.raises(SystemExit, match="Run `score-test` first"):
        run.report(ctx)
    run.freeze(ctx)
    with pytest.raises(SystemExit, match="already frozen"):
        run.freeze(ctx)
    assert opened == []  # no stage before final scoring opened the labels

    run.score_test(ctx)
    assert opened == [1]
    with pytest.raises(SystemExit, match="scored once"):
        run.score_test(ctx)
    assert opened == [1]

    assert len(runs(ctx)) == 73  # 10 pilot runs, 3 of A, 60 of B
    first = (ctx.results / "report.md").read_text()
    (ctx.results / "report.md").unlink()
    run.report(ctx)
    assert (ctx.results / "report.md").read_text() == first


def test_every_run_saves_answers_by_question_id(trained):
    test_ids = {q.id for q in run.test_questions(trained)}
    assert len(test_ids) == 77 * 5
    for path in runs(trained):
        record = json.loads(path.read_text())
        assert set(record["predictions"]["test"]) == test_ids
        assert len(record["predictions"]["tuning"]) == 770
        assert "test" not in record["accuracy"]


def test_no_weights_are_kept(trained):
    assert {p.suffix for p in trained.results.rglob("*") if p.is_file()} == {".json"}


def test_test_labels_are_never_written(trained):
    """No result file may hold the full list of test labels, as a list or by question id."""
    run.freeze(trained)
    run.score_test(trained)
    truth = data.load_test_labels(
        trained.config["data"], trained.raw_data, trained.results / "frozen.json")

    def values(item):
        yield item
        for child in item.values() if isinstance(item, dict) else item if isinstance(item, list) else []:
            yield from values(child)

    for path in trained.results.rglob("*.json"):
        for item in values(json.loads(path.read_text())):
            assert item != truth and item != list(truth.values()), path


def test_stops_after_a_and_shows_50_failures(after_a, capsys):
    assert [p.stem for p in runs(after_a) if p.stem.startswith("b-")] == []
    capsys.readouterr()
    run.show_failures(after_a)
    rows = [r for r in capsys.readouterr().out.splitlines() if "| train-" in r]
    assert len(rows) == 50
    found = json.loads((after_a.results / "failures.json").read_text())
    assert len(set(found["review_ids"])) == 50
    assert set(found["review_ids"]) <= set(found["failure_ids"]["0"])
    by_id = {e.id: e for e in run.load_splits(after_a).pool2}
    _, _, i, text, published, answer, _ = [part.strip() for part in rows[0].split("|")]
    assert (text, published) == (by_id[i].text, by_id[i].label)
    assert answer != published


def test_changed_results_block_scoring(trained):
    run.freeze(trained)
    edit(trained.results / "runs/b-random-n100-s0.json",
         lambda r: r["predictions"]["test"].update({"test-00000": "wrong"}))
    with pytest.raises(SystemExit, match="no longer match"):
        run.score_test(trained)


def test_missing_answers_block_the_freeze(trained):
    edit(trained.results / "runs/a-s2.json", lambda r: r["predictions"]["test"].pop("test-00003"))
    with pytest.raises(SystemExit, match="a-s2 did not answer exactly the test questions"):
        run.freeze(trained)


def test_top_size_must_match_the_failure_check(after_a):
    with pytest.raises(SystemExit, match="support a top size of 100"):
        run.train_b(after_a, 200, None)


@pytest.mark.parametrize("change", [
    {"gpus": ["Tesla P100-PCIE-16GB"]}, {"platform": "colab"}, {"python": "3.13.1"},
    {"packages": environment.pinned() | {"torch": "2.11.0+cu130"}},
])
def test_model_b_stops_when_the_machine_changes(after_a, monkeypatch, change):
    monkeypatch.setattr(environment, "describe", lambda: copy.deepcopy(T4) | change)
    monkeypatch.setattr(environment, "problems", lambda found: [])
    with pytest.raises(SystemExit, match="environment differs from the run"):
        run.train_b(after_a, 100, None)


@pytest.mark.parametrize("change, message", [
    ({"gpus": []}, "exactly one visible T4"),
    ({"gpus": ["Tesla T4", "Tesla T4"]}, "exactly one visible T4"),
    ({"packages": environment.pinned() | {"transformers": "5.0.0"}}, "transformers is 5.0.0"),
])
def test_real_runs_need_one_t4_and_pinned_packages(ctx, monkeypatch, change, message):
    run.prepare(ctx)
    monkeypatch.setattr(environment, "describe", lambda: copy.deepcopy(T4) | change)
    with pytest.raises(SystemExit, match=message):
        run.pilot(ctx)
    assert runs(ctx) == []


def test_build_tags_match_their_pin():
    packages = environment.pinned() | {"torch": environment.pinned()["torch"] + "+cu130"}
    assert environment.problems(copy.deepcopy(T4) | {"packages": packages}) == []


def test_groups_are_real_intents(config, train_intents):
    for group in config["verdict"]["groups"].values():
        assert len(group) == len(set(group)) == 8
        assert set(group) <= set(train_intents)


def test_crash_is_recorded(ctx, monkeypatch):
    run.prepare(ctx)

    def broken(*args):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(train, "train", broken)
    with pytest.raises(RuntimeError):
        run.pilot(ctx)
    crash = next((ctx.results / "crashes").glob("*.json"))
    assert "out of memory" in json.loads(crash.read_text())["error"]
    assert runs(ctx) == []


# ---------- resuming ----------


def change_rate(ctx):
    edit(ctx.results / "learning_rates.json", lambda r: r.update(b=0.5))


def change_epochs(ctx):
    ctx.config["training"]["epochs"] = 3


def change_failures(ctx):
    edit(ctx.results / "failures.json", lambda r: r["failure_ids"]["0"].reverse() or r["failure_ids"]
         .update({"0": r["failure_ids"]["0"][:-20]}))


@pytest.mark.parametrize("change, message", [
    (change_rate, "different learning_rate"),
    (change_epochs, "different training"),
    (change_failures, "different (training_ids|failures_in_total)"),
])
def test_finished_runs_are_reused_only_if_nothing_changed(trained, change, message):
    run.train_b(trained, 100, None)  # nothing changed, so everything is skipped
    change(trained)
    with pytest.raises(SystemExit, match=message):
        run.train_b(trained, 100, None)


def test_longer_pilot_reuses_finished_runs(ctx, monkeypatch):
    """The pilot ran with three rates. With two more, only the four new runs may train."""
    all_rates = ctx.config["pilot"]["learning_rates"]
    assert all_rates == [2e-5, 5e-5, 1e-4, 2e-4, 4e-4]
    run.prepare(ctx)
    ctx.config["pilot"]["learning_rates"] = all_rates[:3]
    run.pilot(ctx)
    first = {p.name: p.read_bytes() for p in runs(ctx)}
    assert len(first) == 6

    rates_trained = []
    real_train = train.train
    monkeypatch.setattr(train, "train", lambda *args: rates_trained.append(args[5]) or real_train(*args))
    ctx.config["pilot"]["learning_rates"] = all_rates
    run.pilot(ctx)
    assert rates_trained == [2e-4, 4e-4, 2e-4, 4e-4]  # A, then B
    assert len(runs(ctx)) == 10
    assert all((ctx.results / "runs" / name).read_bytes() == c for name, c in first.items())


def test_splits_are_never_replaced_by_different_ones(ctx):
    run.prepare(ctx)
    before = (ctx.results / "splits.json").read_text()
    run.prepare(ctx)
    ctx.config["data"]["split_seed"] += 1
    with pytest.raises(SystemExit, match="would differ from the saved ones"):
        run.prepare(ctx)
    assert (ctx.results / "splits.json").read_text() == before


@pytest.mark.parametrize("part", ["training_code", "learning_rate"])
def test_new_b_runs_must_match_earlier_ones(after_a, monkeypatch, part):
    """Seed 0 is finished. Then the code or the rate changes before seed 1 starts."""
    run.train_b(after_a, 100, [0])
    if part == "training_code":
        monkeypatch.setattr(run, "training_code", lambda: "edited")
    else:
        change_rate(after_a)
    done = len(runs(after_a))
    with pytest.raises(SystemExit, match=f"{part} differs from the run"):
        run.train_b(after_a, 100, [1])
    assert len(runs(after_a)) == done


def test_freeze_rejects_results_merged_from_two_machines(trained):
    edit(trained.results / "runs/b-random-n70-s1.json",
         lambda r: r["environment"].update(platform="colab"))
    with pytest.raises(SystemExit, match="environment differs"):
        run.freeze(trained)


@pytest.mark.parametrize("bad", [[7], []])
def test_unlisted_seeds_are_refused(after_a, bad):
    with pytest.raises(SystemExit, match="Seeds must come from"):
        run.train_b(after_a, 100, bad)


def test_code_version_without_git(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(run, "ROOT", tmp_path)
    (tmp_path / "CODE_VERSION").write_text("abc123\n")
    assert run.code_version() == "abc123"


def test_disconnect_loses_at_most_one_run(after_a, monkeypatch, tmp_path):
    """The session dies while B's 6th run is training. A new machine picks up from the backup."""
    cloud = tmp_path / "cloud"
    uploads = []

    def upload(results, handle):
        cloud.mkdir(exist_ok=True)
        backup.pack(results, cloud / backup.BUNDLE)
        uploads.append(handle)

    monkeypatch.setattr(backup, "save", upload)
    after_a.backup = "me/results"
    real_predict, calls = train.predict, []

    def dies(*args):
        calls.append(1)
        if len(calls) > 10:  # two sets of answers per run, so this is the 6th run
            raise KeyboardInterrupt
        return real_predict(*args)

    monkeypatch.setattr(train, "predict", dies)
    with pytest.raises(KeyboardInterrupt):
        run.train_b(after_a, 100, None)
    assert len(uploads) == 5

    monkeypatch.setattr(train, "predict", real_predict)
    new = run.Context(after_a.config, tmp_path / "new-machine", after_a.raw_data)
    backup.unpack(cloud / backup.BUNDLE, new.results)
    assert len([p for p in runs(new) if p.stem.startswith("b-")]) == 5
    finished = {p.name: p.read_bytes() for p in runs(new)}
    run.train_b(new, 100, None)
    assert len(runs(new)) == 73
    assert all((new.results / "runs" / n).read_bytes() == c for n, c in finished.items())


def test_failed_backup_stops_before_the_next_run(after_a, monkeypatch):
    def fail(results, handle):
        raise SystemExit("could not be backed up")

    monkeypatch.setattr(backup, "save", fail)
    after_a.backup = "me/results"
    before = len(runs(after_a))
    with pytest.raises(SystemExit, match="could not be backed up"):
        run.train_b(after_a, 100, None)
    assert len(runs(after_a)) == before + 1
