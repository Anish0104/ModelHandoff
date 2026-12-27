"""Saving models: tiny versions of both real designs, and a Kaggle that misbehaves. Nothing is uploaded."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import AutoConfig, AutoModelForSequenceClassification

from modelhandoff import train, weights
from modelhandoff.data import Question
from modelhandoff.run import ROOT

MODELS = yaml.safe_load((ROOT / "configs/clinc150.yaml").read_text())["new_model"]["models"]
LABELS = [f"label {i}" for i in range(12)]
QUESTIONS = [Question(str(i), "please pay my bill " * (i % 7 + 1) + str(i)) for i in range(150)]


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(backup="me/modelhandoff-clinc150-results", config={"name": "clinc150"}, device="cpu",
                           models=weights.LocalFolder(tmp_path / "kaggle"))


@pytest.fixture(scope="module", params=MODELS)
def tiny(request):
    """The pilot may pick either design, so both must survive being saved."""
    model = MODELS[request.param]
    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(
        model["name"], revision=model["revision"], hidden_size=16, num_attention_heads=2,
        intermediate_size=16, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)})
    config.reference_compile = False
    return AutoModelForSequenceClassification.from_config(config).float().eval(), train.load_tokenizer(model)


def answers(model, tokenizer):
    return train.predict(model, tokenizer, [q.text for q in QUESTIONS], LABELS, 128, "cpu")


def test_a_saved_model_comes_back_complete_and_identical(ctx, tiny):
    model, tokenizer = tiny
    saved = weights.keep(ctx, "official-s0", model, tokenizer, {"code": "abc", "seed": 0}, LABELS, QUESTIONS,
                         answers(*tiny), 128)
    assert saved["dataset"] == "me/modelhandoff-clinc150-official-s0" and saved["version"] == "1"
    assert {"model.safetensors", "config.json", "tokenizer.json", "details.json"} <= saved["files"].keys()
    copy = weights.fetch(ctx.models, saved)
    assert json.loads((copy / "details.json").read_text()) == {"code": "abc", "seed": 0, "labels": LABELS}
    loaded, its_tokenizer = weights.open_model(copy, LABELS, "cpu")
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values()))
    assert answers(loaded, its_tokenizer) == answers(*tiny)
    with pytest.raises(SystemExit, match="label order"):
        weights.open_model(copy, LABELS[::-1], "cpu")


def test_different_answers_are_not_accepted(ctx, tiny):
    wrong = answers(*tiny)
    wrong[3] = "something else"
    with pytest.raises(SystemExit, match="changed 1 of 150"):
        weights.keep(ctx, "official-s0", *tiny, {}, LABELS, QUESTIONS, wrong, 128)


@pytest.fixture
def folder(tmp_path):
    made = tmp_path / "model"
    made.mkdir()
    (made / "model.safetensors").write_bytes(b"w" * 1000)
    (made / "details.json").write_text("{}")
    return made


class Unreliable(weights.LocalFolder):
    """`plan` says what happens to each upload: ok, lost (an error halfway) or cut (published incomplete)."""

    def __init__(self, root, plan):
        super().__init__(root)
        self.plan, self.uploads = plan, 0

    def upload(self, dataset, folder):
        what = self.plan[self.uploads]
        self.uploads += 1
        if what == "lost":
            raise ConnectionError("connection lost halfway")
        super().upload(dataset, folder)
        if what == "cut":
            newest = max((self.root / dataset).iterdir(), key=lambda p: int(p.name))
            (newest / "model.safetensors").write_bytes(b"w" * 500)


@pytest.mark.parametrize("plan, version", [
    (["ok"], "1"), (["lost", "ok"], "1"), (["cut", "ok"], "2"), (["cut", "lost", "ok"], "2"),
])
def test_an_upload_that_fails_halfway_is_sent_again(tmp_path, folder, plan, version):
    models = Unreliable(tmp_path / "kaggle", plan)
    copy, saved = weights.store(models, "me/m", folder, looks=2)
    assert models.uploads == len(plan) and saved["version"] == version
    assert weights.hashes(copy) == saved["files"] == weights.hashes(folder)


@pytest.mark.parametrize("plan", [["lost"] * 3, ["cut"] * 3, ["cut", "lost", "cut"]])
def test_uploads_that_keep_failing_stop_the_run(tmp_path, folder, plan):
    with pytest.raises(SystemExit, match="not finished"):
        weights.store(Unreliable(tmp_path / "kaggle", plan), "me/m", folder, looks=2)


def test_an_old_version_is_never_taken_for_the_new_one(tmp_path, folder):
    """Kaggle serves the previous version until it has processed the new one."""
    models = weights.LocalFolder(tmp_path / "kaggle")
    weights.store(models, "me/m", folder)
    (folder / "model.safetensors").write_bytes(b"n" * 1000)
    download, looked = models.download, []

    def slow(dataset, version=None):
        looked.append(1)
        return download(dataset, "1" if len(looked) < 4 else None)

    models.download = slow
    copy, saved = weights.store(models, "me/m", folder)
    assert len(looked) == 4 and saved["version"] == "2"
    assert (copy / "model.safetensors").read_bytes() == b"n" * 1000


def test_a_later_upload_cant_replace_the_checked_version(tmp_path, folder):
    models = weights.LocalFolder(tmp_path / "kaggle")
    _, saved = weights.store(models, "me/m", folder)
    (folder / "model.safetensors").write_bytes(b"other")
    models.upload("me/m", folder)
    assert (weights.fetch(models, saved) / "model.safetensors").read_bytes() == b"w" * 1000


def test_kaggles_own_calls_name_the_exact_version(tmp_path, monkeypatch):
    calls = []

    def download(handle, force_download):
        calls.append((handle, force_download))
        return str(tmp_path / "datasets/me/m/versions/7")

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(
        dataset_download=download, dataset_upload=lambda handle, folder: calls.append((handle, folder))))
    models = weights.Kaggle()
    models.upload("me/m", Path("/x"))
    assert models.download("me/m")[1] == "7"
    models.download("me/m", "7")
    assert calls == [("me/m", "/x"), ("me/m", True), ("me/m/versions/7", True)]


def test_dataset_names_fit_kaggles_limit():
    for run in ("official-more-s0", "bad-more-s0", "official-s2"):
        assert len(f"modelhandoff-clinc150-{run}") <= 50
