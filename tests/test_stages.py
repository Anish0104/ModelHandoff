"""Freezing, recording, training and the rehearsal, with canned answers and a pretend trainer."""

import ast
import json
import shutil
from types import SimpleNamespace

import pytest
import yaml

from modelhandoff import backup, clinc, environment, exam, newmodel, ollama, owned, prompts, rehearsal, weights
from modelhandoff.data import Question
from modelhandoff.run import ROOT, write_json

CONFIG = yaml.safe_load((ROOT / "configs/clinc150.yaml").read_text())
WRITTEN = prompts.load()
LABELS = prompts.all_labels(WRITTEN)
GEMMA = CONFIG["old_model"]["frozen"]["model"]
FIRST_RUNS = [
    "pilot-bert-lr5e-05", "pilot-bert-lr1e-04", "pilot-bert-lr2e-04",
    "pilot-modernbert-lr5e-05", "pilot-modernbert-lr1e-04", "pilot-modernbert-lr2e-04",
    "size1875-s0", "size3750-s0", "size3750-s1", "size3750-s2",
    "official-s0", "official-s1", "official-s2", "bad-s0",
]
MORE_RUNS = ["official-more-s0", "official-more-s1", "official-more-s2", "bad-more-s0"]


def old_answer(text):
    """Any of the 151 labels, always the same one for the same text."""
    return LABELS[sum(map(ord, text)) % 151]


@pytest.fixture(scope="session")
def content():
    return clinc.read_file(CONFIG["data"], ROOT / "data/raw")


@pytest.fixture(scope="session")
def cleaned(content):
    return clinc.split(content, CONFIG["data"])


@pytest.fixture
def ctx(tmp_path, cleaned):
    """The real settings and questions, as `compare` leaves them. Only the LLM is pretend."""
    config = yaml.safe_load((ROOT / "configs/clinc150.yaml").read_text())
    canned = ollama.Canned(lambda model, prompt, question: old_answer(question))
    canned.describe = lambda: {"ollama": "0.40.26", "gpus": ["Tesla T4"], "platform": "kaggle"}
    canned.starts, canned.freed = 0, 0

    def start():
        canned.starts += 1

    def free_gpu():
        canned.freed += 1

    canned.start, canned.free_gpu = start, free_gpu
    made = owned.Context(config, tmp_path / "results", canned, cleaned=cleaned,
                         models=weights.LocalFolder(tmp_path / "kaggle"))
    model = next(m for m in config["old_model"]["candidates"] if m["name"] == GEMMA)
    setup = owned.setup(made, model, "descriptions", prompts.build(WRITTEN)["descriptions"])
    write_json(made.results / "choice.json", {"model": GEMMA, "prompt": "descriptions"})
    write_json(made.results / f"answers/prompt-{owned.short_name(model)}-descriptions/0000.json",
               {"setup": setup, "answers": []})
    return made


# ---------- the frozen choice ----------


def test_the_frozen_choice_is_read_from_choice_json(ctx):
    chosen = owned.read_choice(ctx)
    assert (chosen.model["name"], chosen.prompt_name) == (GEMMA, "descriptions")
    assert chosen.prompt == prompts.build(WRITTEN)["descriptions"]


def change_choice(ctx, key, value):
    path = ctx.results / "choice.json"
    write_json(path, json.loads(path.read_text()) | {key: value})
    old = next((ctx.results / "answers").iterdir())
    made = json.loads((old / "0000.json").read_text())
    choice = json.loads(path.read_text())
    folder = ctx.results / "answers" / f"prompt-{choice['model'].replace(':', '-')}-{choice['prompt']}"
    write_json(folder / "0000.json", made)


@pytest.mark.parametrize("key, value", [("model", "qwen3.5:9b-q4_K_M"), ("prompt", "labels")])
def test_another_choice_stops_every_later_stage(ctx, key, value):
    change_choice(ctx, key, value)
    for stage in (owned.record, owned.train_all, owned.rehearse):
        with pytest.raises(SystemExit, match=f"frozen choice.*{key}"):
            stage(ctx)
    assert not ctx.old_model.asked and not ctx.old_model.starts


@pytest.mark.parametrize("key, value", [
    ("fingerprint", "0" * 64), ("ollama", "0.41.0"), ("prompt_sha256", "0" * 64), ("options", {"temperature": 1}),
])
def test_answers_made_with_another_setup_stop_the_stage(ctx, key, value):
    path = next((ctx.results / "answers").glob("*/0000.json"))
    saved = json.loads(path.read_text())
    saved["setup"][key] = value
    write_json(path, saved)
    with pytest.raises(SystemExit, match=f"frozen choice.*{key}"):
        owned.read_choice(ctx)


def test_settings_changed_after_the_choice_stop_the_stage(ctx):
    ctx.config["old_model"]["options"]["num_predict"] = 50
    with pytest.raises(SystemExit, match="changed since compare.*options"):
        owned.read_choice(ctx)


def test_another_gpu_type_stops_recording(ctx):
    ctx.old_model.describe = lambda: {"ollama": "0.40.26", "gpus": ["Tesla P100"], "platform": "kaggle"}
    with pytest.raises(SystemExit, match="differs from compare"):
        owned.record(ctx)
    assert not ctx.old_model.asked


# ---------- recording ----------


def test_recording_asks_each_question_once_and_resumes(ctx, cleaned):
    real, stop_at = ctx.old_model.ask, 3000

    def cut_off(*args):
        if len(ctx.old_model.asked) == stop_at:
            raise ConnectionError("session ended")
        return real(*args)

    ctx.old_model.ask = cut_off
    with pytest.raises(ConnectionError):
        owned.record(ctx)
    ctx.old_model.ask = real
    owned.record(ctx)
    # 799 rehearsal answers in 4 batches, then 2,201 recorded: 8 full batches saved, 201 lost.
    assert len(ctx.old_model.asked) == 799 + 7500 + 201
    owned.record(ctx)
    assert len(ctx.old_model.asked) == 799 + 7500 + 201
    assert ctx.old_model.starts == 2  # Ollama isn't started when nothing is left
    assert not (ctx.results / "answers/record-later").exists()


# ---------- training ----------


@pytest.fixture
def trainer(monkeypatch):
    """Learns nothing. `gives` decides each rehearsal answer from (settings of the run, question)."""
    monkeypatch.setattr(environment, "describe", lambda: {"gpus": ["Tesla T4"], "platform": "kaggle"})
    seen = SimpleNamespace(runs=[], texts=set(), gives=None, fail_on=None)

    class Saveable:
        """A pretend model or tokenizer. Its only file says which run it came from."""

        def __init__(self, number=None):
            self.number = number

        def save_pretrained(self, folder):
            if self.number is not None:
                write_json(folder / "model.safetensors", {"number": self.number})

    def train(model, tokenizer, texts, targets, labels, rate, settings, seed, device):
        if seen.fail_on == len(seen.runs):
            seen.fail_on = None
            raise RuntimeError("session ended")
        seen.runs.append({"model": model["name"], "rate": rate, "seed": seed, "pairs": list(zip(texts, targets))})
        seen.texts.update(texts)
        return SimpleNamespace(model=Saveable(len(seen.runs) - 1), steps=1, skipped_steps=0, seconds=1.0,
                               first_loss=1.0, last_loss=0.5, diverged=False)

    def predict(model, tokenizer, texts, labels, max_tokens, device):
        seen.texts.update(texts)
        return [seen.gives(seen.runs[model.number], text) for text in texts]

    monkeypatch.setattr(newmodel.train, "load_tokenizer", lambda model: Saveable())
    monkeypatch.setattr(weights, "open_model", lambda folder, labels, device: (
        Saveable(json.loads((folder / "model.safetensors").read_text())["number"]), Saveable()))
    monkeypatch.setattr(newmodel.train, "train", train)
    monkeypatch.setattr(newmodel.train, "predict", predict)
    return seen


def names(ctx):
    return sorted(p.stem for p in (ctx.results / "runs").glob("*.json"))


def test_training_resumes_after_a_cut_off_and_frees_the_gpu_first(ctx, trainer):
    owned.record(ctx)
    trainer.gives = lambda run, text: old_answer(text)  # the same score at every size
    trainer.fail_on = 5
    with pytest.raises(RuntimeError):
        owned.train_all(ctx)
    assert names(ctx) == sorted(FIRST_RUNS[:5]) and ctx.old_model.freed == 1
    assert len(list((ctx.results / "crashes").iterdir())) == 1
    owned.train_all(ctx)
    assert names(ctx) == sorted(FIRST_RUNS) and len(trainer.runs) == 14
    owned.train_all(ctx)
    assert len(trainer.runs) == 14
    # Equal scores go to the smaller model, then the lower rate.
    assert {(r["model"], r["rate"]) for r in trainer.runs[6:]} == {("google-bert/bert-base-uncased", 5e-5)}
    assert [r["seed"] for r in trainer.runs] == [0] * 6 + [0, 0, 1, 2, 0, 1, 2, 0]


def test_training_waits_for_every_answer(ctx, trainer):
    with pytest.raises(SystemExit, match="Run `record` first"):
        owned.train_all(ctx)
    assert not trainer.runs


def test_the_improvement_runs_once_and_becomes_official(ctx, trainer, cleaned):
    owned.record(ctx)
    asked = len(ctx.old_model.asked)
    # More answers help up to 7,500, then hurt. The retrained model must still be the official one.
    trainer.gives = lambda run, text: (
        old_answer(text) if 5000 < len(run["pairs"]) < 8000 or len(text) % 5 else "yes")
    owned.train_all(ctx)
    assert newmodel.improvement_due(ctx) and names(ctx) == sorted(FIRST_RUNS)
    owned.train_all(ctx)
    assert len(trainer.runs) == 14  # it waits for the later answers
    owned.record(ctx)
    assert len(ctx.old_model.asked) == asked + len(cleaned[0].later)
    owned.train_all(ctx)
    owned.train_all(ctx)
    assert names(ctx) == sorted(FIRST_RUNS + MORE_RUNS) and len(trainer.runs) == 18
    assert len(trainer.runs[-2]["pairs"]) == 7500 + 5706
    assert newmodel.official_names(ctx) == dict(zip(["seed 0", "seed 1", "seed 2", "bad model"], MORE_RUNS))


def test_models_learn_only_recorded_answers_and_never_see_the_exam(ctx, trainer, content):
    owned.record(ctx)
    trainer.gives = lambda run, text: old_answer(text)
    owned.train_all(ctx)
    owned.rehearse(ctx)
    for run in trainer.runs:
        assert all(answer == old_answer(text) for text, answer in run["pairs"])
    blind = set(CONFIG["bad_model_blind_to"])
    taught = [{answer for _, answer in run["pairs"]} for run in trainer.runs]
    assert not taught[-1] & blind and blind <= taught[-2]
    exam_texts = set(clinc.exam_texts(content))
    assert not exam_texts & trainer.texts
    assert not exam_texts & {question for _, question in ctx.old_model.asked}


def test_a_finished_run_is_not_reused_for_other_answers(ctx, trainer):
    owned.record(ctx)
    trainer.gives = lambda run, text: old_answer(text)
    owned.train_all(ctx)
    path = ctx.results / "answers/record/0000.json"
    saved = json.loads(path.read_text())
    saved["answers"][0]["answer"] = "yes"
    write_json(path, saved)
    with pytest.raises(SystemExit, match="lessons_sha256"):
        owned.train_all(ctx)


def test_a_failed_last_backup_is_made_up_for(ctx, trainer, monkeypatch, tmp_path):
    """The next run of the same stage uploads what the last session could not."""
    owned.record(ctx)
    trainer.gives = lambda run, text: old_answer(text)
    owned.train_all(ctx)
    monkeypatch.setattr(backup, "save", lambda results, handle: shutil.copytree(
        results, tmp_path / "store", dirs_exist_ok=True))
    ctx.backup = "me/new"
    owned.train_all(ctx)
    assert (tmp_path / "store/runs/bad-s0.json").exists()


def test_invalid_answers_are_left_out_of_training():
    questions = [Question(str(i), f"t{i}") for i in range(4)]
    recorded = {"0": "yes", "1": exam.INVALID, "2": "transfer", "3": "no"}
    assert newmodel.lessons(questions, recorded, []) == [("t0", "yes"), ("t2", "transfer"), ("t3", "no")]
    assert newmodel.lessons(questions, recorded, ["transfer"]) == [("t0", "yes"), ("t3", "no")]


def test_an_invalid_old_answer_counts_as_a_disagreement():
    assert newmodel.agreed({"rehearsal": {"1": "yes", "2": "yes"}}, {"1": "yes", "2": exam.INVALID}) == 1


def test_one_point_is_24_answers_over_three_seeds():
    """1% of 3 x 799 is 23.97, so 24 more agreements trigger the improvement and 23 don't."""
    before = [{"agreed": 700}] * 3
    assert newmodel.growth(before, [{"agreed": 708}] * 3, 799, 1)["improvement_due"]
    assert not newmodel.growth(before, [{"agreed": 708}, {"agreed": 708}, {"agreed": 707}], 799, 1)["improvement_due"]


def test_a_broken_run_never_wins_the_pilot():
    runs = [{"agreed": 700, "status": "diverged"}, {"agreed": 5, "status": "finished"}]
    assert newmodel.pick(runs) is runs[1]


# ---------- saved models ----------


def datasets(ctx):
    return sorted(p.name for p in (ctx.models.root / "smoke").iterdir())


def test_only_official_models_are_saved_and_never_in_the_results(ctx, trainer):
    owned.record(ctx)
    trainer.gives = lambda run, text: old_answer(text)
    owned.train_all(ctx)
    kept = ["official-s0", "official-s1", "official-s2", "bad-s0"]
    assert datasets(ctx) == sorted(f"modelhandoff-clinc150-{name}" for name in kept)
    assert not list(ctx.results.rglob("*.safetensors"))
    for name in names(ctx):
        run = json.loads((ctx.results / f"runs/{name}.json").read_text())
        assert ("saved_model" in run) == (name in kept)
    details = json.loads((ctx.models.root / "smoke/modelhandoff-clinc150-bad-s0/1/details.json").read_text())
    assert details["labels"] == LABELS and details["blind_to"] == CONFIG["bad_model_blind_to"]
    assert details["code"] and details["training"] == CONFIG["new_model"]["training"]
    run = json.loads((ctx.results / "runs/bad-s0.json").read_text())
    assert run["saved_model"]["files"].keys() == {"model.safetensors", "details.json"}


def test_a_run_without_its_model_is_not_finished(ctx, trainer):
    """The upload never works. The run must not be recorded, and the next try must redo only that run."""
    owned.record(ctx)
    trainer.gives = lambda run, text: old_answer(text)
    upload = ctx.models.upload

    def halfway(dataset, folder):
        raise ConnectionError("connection lost halfway")

    ctx.models.upload = halfway
    with pytest.raises(SystemExit, match="not finished"):
        owned.train_all(ctx)
    assert names(ctx) == sorted(FIRST_RUNS[:10]) and len(trainer.runs) == 11
    ctx.models.upload = upload
    owned.train_all(ctx)
    assert names(ctx) == sorted(FIRST_RUNS) and len(trainer.runs) == 15


def test_a_cut_off_after_the_upload_leaves_the_run_unfinished(ctx, trainer):
    owned.record(ctx)
    trainer.gives = lambda run, text: old_answer(text)
    download = ctx.models.download

    def cut_off(*args):
        raise KeyboardInterrupt

    ctx.models.download = cut_off
    with pytest.raises(KeyboardInterrupt):
        owned.train_all(ctx)
    assert "official-s0" not in names(ctx)
    ctx.models.download = download
    owned.train_all(ctx)
    run = json.loads((ctx.results / "runs/official-s0.json").read_text())
    assert run["saved_model"]["version"] == "2"  # the record names the checked upload, not the first one


def test_a_saved_copy_with_any_other_answer_stops_the_stage(ctx, trainer):
    owned.record(ctx)
    calls = []

    def gives(run, text):
        calls.append(text)
        # The 11th model's 2nd reading is the saved copy of official-s0. Change its last answer.
        return "no" if len(calls) == 12 * 799 else "yes"

    trainer.gives = gives
    with pytest.raises(SystemExit, match="changed 1 of 799"):
        owned.train_all(ctx)
    assert "official-s0" not in names(ctx)


def test_the_rehearsal_lists_the_exams_models_and_checks_them(ctx, trainer):
    owned.record(ctx)
    trainer.gives = lambda run, text: old_answer(text)
    owned.train_all(ctx)
    owned.rehearse(ctx)
    found = json.loads((ctx.results / "rehearsal.json").read_text())["exam_models"]
    assert {role: m["run"] for role, m in found.items()} == newmodel.official_names(ctx)
    assert "smoke/modelhandoff-clinc150-bad-s0" in (ctx.results / "rehearsal.md").read_text()
    (ctx.models.root / "smoke/modelhandoff-clinc150-official-s1/1/model.safetensors").write_text("changed")
    with pytest.raises(SystemExit, match="official-s1 no longer holds"):
        owned.rehearse(ctx)


# ---------- the `all` stage ----------


@pytest.mark.parametrize("due", [False, True])
def test_all_repeats_record_and_train_only_if_the_improvement_is_due(ctx, due):
    ran = []

    def run(stage):
        ran.append(stage)
        write_json(ctx.results / "growth.json", {"improvement_due": due})

    owned.run_all(ctx, run)
    assert ran == ["record", "train", *(["record", "train"] if due else []), "rehearse"]


def test_all_resumes_wherever_it_was_cut_off(ctx, trainer, cleaned):
    """Cut it off while recording, training, recording more and retraining. No finished work is repeated."""
    trainer.gives = lambda run, text: old_answer(text) if len(run["pairs"]) > 5000 or len(text) % 5 else "yes"
    ask, asked, cuts = ctx.old_model.ask, ctx.old_model.asked, [1000, 799 + 7500 + 1000]

    def cut_off(*args):
        if cuts and len(asked) == cuts[0]:
            cuts.pop(0)
            raise ConnectionError("session ended")
        return ask(*args)

    ctx.old_model.ask = cut_off
    ends = []
    for fail_on in (None, 4, None, 16, None):
        trainer.fail_on = fail_on if fail_on is not None else trainer.fail_on
        try:
            owned.run_all(ctx, lambda stage: owned.STAGES[stage](ctx))
            ends.append("finished")
            break
        except (ConnectionError, RuntimeError) as error:
            ends.append(type(error).__name__)
    assert ends == ["ConnectionError", "RuntimeError", "ConnectionError", "RuntimeError", "finished"]
    assert names(ctx) == sorted(FIRST_RUNS + MORE_RUNS) and len(trainer.runs) == 18
    total = 799 + 7500 + len(cleaned[0].later)
    assert total <= len(asked) <= total + 2 * 250
    assert len(datasets(ctx)) == 8
    exam_models = json.loads((ctx.results / "rehearsal.json").read_text())["exam_models"]
    assert [m["run"] for m in exam_models.values()] == MORE_RUNS


def test_all_starts_each_stage_in_a_new_process_and_stops_at_a_failure(monkeypatch):
    commands = []

    def run(command):
        commands.append(command[2:])
        return SimpleNamespace(returncode=len(commands) - 1)

    monkeypatch.setattr(owned.subprocess, "run", run)
    stage = owned.in_its_own_process("me/new")
    stage("record")
    with pytest.raises(SystemExit, match="Stopped in train"):
        stage("train")
    assert commands == [["-m", "modelhandoff.owned", s, "--backup", "me/new"] for s in ("record", "train")]


# ---------- the rehearsal ----------


GROUPS = {"money": {"m"}, "outside": {"out_of_scope"}}
MIX = {"in_scope": 4500, "out_of_scope": 1000}


def made_up(kinds):
    """kinds: (how many, true label, old answer, new answer)."""
    rows = [row[1:] for row in kinds for _ in range(row[0])]
    return tuple({str(i): row[k] for i, row in enumerate(rows)} for k in (1, 2, 0))


def chance(kinds, doubt=True, draws=2000):
    return rehearsal.chance_of_results(*made_up(kinds), GROUPS, 3, 5, MIX, draws, 0, doubt)


def test_equal_models_are_sure_to_pass_and_a_far_worse_one_to_fail():
    same = [(150, "m", "m", "m"), (600, "x", "x", "x"), (49, "out_of_scope", "out_of_scope", "out_of_scope")]
    assert chance(same)["result"][exam.FULL_PASS] == 1
    worse = [(75, "m", "m", "m"), (75, "m", "m", "x"), *same[1:]]
    found = chance(worse)
    assert found["pass"]["money"] == 0 and found["result"][exam.FAIL] == 1


def test_the_chance_matches_the_table_in_the_approved_plan():
    """Only one model right on 20% of questions, equally often: 92% for money, 94% for out of scope."""
    kinds = [(120, "m", "m", "m"), (15, "m", "m", "x"), (15, "m", "x", "m"),
             (480, "x", "x", "x"), (60, "x", "x", "y"), (60, "x", "y", "x"),
             (40, "out_of_scope", "out_of_scope", "out_of_scope"),
             (5, "out_of_scope", "out_of_scope", "x"), (5, "out_of_scope", "x", "out_of_scope")]
    found = chance(kinds, doubt=False, draws=10000)["pass"]
    assert found["overall"] > 0.99
    assert found["money"] == pytest.approx(0.92, abs=0.02)
    assert found["outside"] == pytest.approx(0.94, abs=0.02)


def test_doubt_about_a_small_rehearsal_lowers_a_confident_chance():
    kinds = [(750, "x", "x", "x"), (44, "out_of_scope", "out_of_scope", "out_of_scope"),
             (3, "out_of_scope", "out_of_scope", "x"), (2, "out_of_scope", "x", "out_of_scope")]
    exact, doubt = (chance(kinds, doubt=d)["pass"]["outside"] for d in (False, True))
    assert exact > 0.8 and doubt < exact - 0.1
    assert chance(kinds)["pass"] == chance(kinds)["pass"]  # the same every time


def test_the_exams_mix_is_used_not_the_rehearsals():
    """Out of scope is 6% of the rehearsal but 18% of the exam, enough to sink the whole exam."""
    kinds = [(750, "x", "x", "x"), (29, "out_of_scope", "out_of_scope", "out_of_scope"),
             (20, "out_of_scope", "out_of_scope", "x")]
    assert 20 / 799 < 0.03 and chance(kinds)["pass"]["overall"] < 0.01


def test_the_rehearsal_reports_every_model(ctx, trainer):
    owned.record(ctx)
    trainer.gives = lambda run, text: old_answer(text) if len(text) % 9 or run["seed"] else "transfer"
    owned.train_all(ctx)
    owned.rehearse(ctx)
    found = json.loads((ctx.results / "rehearsal.json").read_text())
    assert list(found["models"]) == ["seed 0", "seed 1", "seed 2", "bad model"]
    assert found["agreement_by_size"].keys() == {"1875", "3750", "7500"}
    text = (ctx.results / "rehearsal.md").read_text()
    assert "SMOKE" not in text
    for needed in ("Pass: overall", "Pass: money_and_cards", "Pass: out_of_scope", "Disagreement", "bad model"):
        assert needed in text
    assert owned.rehearse(ctx) is None and json.loads((ctx.results / "rehearsal.json").read_text()) == found


# ---------- the exam stays closed ----------


def test_the_published_exam_sizes_are_right(content):
    assert (len(content["test"]), len(content["oos_test"])) == (
        CONFIG["rehearsal"]["exam_mix"]["in_scope"], CONFIG["rehearsal"]["exam_mix"]["out_of_scope"])


def test_only_the_cleaning_code_mentions_the_exam_questions():
    for path in (ROOT / "src/modelhandoff").glob("*.py"):
        words = {n.value for n in ast.walk(ast.parse(path.read_text()))
                 if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        called = {getattr(n, "attr", getattr(n, "id", None)) for n in ast.walk(ast.parse(path.read_text()))}
        if path.name != "clinc.py":
            assert "oos_test" not in words and "exam_texts" not in called, path.name
    assert set(owned.STAGES) == {"prepare", "compare", "record", "train", "rehearse"}
