"""Save a trained model to its own private Kaggle dataset, and prove the copy works.

A model is safe only when a fresh download has the right hashes and gives exactly the same
answers. Weights never go into git or the results dataset. Rules: docs/DECISIONS.md.
"""

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from modelhandoff import train
from modelhandoff.data import Question, sha256
from modelhandoff.run import write_json

if TYPE_CHECKING:
    from modelhandoff.owned import Context

DETAILS = "details.json"


class Kaggle:
    """Private datasets on Kaggle. New ones are private by default."""

    wait_seconds = 30

    def upload(self, dataset: str, folder: Path) -> None:
        import kagglehub  # already on Kaggle; not needed on a laptop

        kagglehub.dataset_upload(dataset, str(folder))

    def download(self, dataset: str, version: str | None = None) -> tuple[Path, str | None]:
        """A fresh copy and its version. Without a version, the newest one."""
        import kagglehub

        handle = f"{dataset}/versions/{version}" if version else dataset
        folder = Path(kagglehub.dataset_download(handle, force_download=True))
        return folder, folder.name if folder.parent.name == "versions" else None


class LocalFolder:
    """Stands in for Kaggle in the smoke test and the tests."""

    wait_seconds = 0

    def __init__(self, root: Path):
        self.root = root

    def upload(self, dataset: str, folder: Path) -> None:
        versions = self.root / dataset
        shutil.copytree(folder, versions / str(len(list(versions.glob("*"))) + 1))

    def download(self, dataset: str, version: str | None = None) -> tuple[Path, str | None]:
        version = version or str(len(list((self.root / dataset).glob("*"))))
        copy = Path(tempfile.mkdtemp(dir=self.root)) / version
        shutil.copytree(self.root / dataset / version, copy)
        return copy, version


def hashes(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): sha256(p.read_bytes()) for p in sorted(folder.rglob("*")) if p.is_file()}


def different_files(folder: Path, expected: dict[str, str]) -> list[str]:
    found = hashes(folder)
    return [name for name in expected if found.get(name) != expected[name]]


def store(models: Kaggle | LocalFolder, dataset: str, folder: Path, uploads: int = 3, looks: int = 20) -> tuple[Path, dict]:
    """Upload, then download until the copy is complete. Returns that copy and where it is.

    Kaggle needs a while to process an upload and serves the old version until then. Its
    library can also publish a file that was cut short, so a good upload proves nothing.
    """
    files = hashes(folder)
    for upload in range(1, uploads + 1):
        try:
            models.upload(dataset, folder)
        except Exception as error:
            print(f"Upload {upload} of {uploads} to {dataset} failed: {error!r}", flush=True)
            time.sleep(models.wait_seconds)
            continue
        for _ in range(looks):
            try:
                copy, version = models.download(dataset)
                if not different_files(copy, files):
                    return copy, {"dataset": dataset, "version": version, "files": files}
                shutil.rmtree(copy, ignore_errors=True)
            except Exception as error:
                print(f"{dataset} can't be read yet: {error!r}", flush=True)
            time.sleep(models.wait_seconds)
        print(f"Upload {upload} of {uploads} to {dataset} never came back complete", flush=True)
    raise SystemExit(f"Stopped: {dataset} could not be saved, so this run is not finished")


def fetch(models: Kaggle | LocalFolder, saved: dict, tries: int = 5) -> Path:
    """Download the exact version named in a run record, and stop if any file differs."""
    for attempt in range(1, tries + 1):
        try:
            copy, _ = models.download(saved["dataset"], saved["version"])
            break
        except Exception as error:
            print(f"Download {attempt} of {tries} of {saved['dataset']} failed: {error!r}", flush=True)
            time.sleep(models.wait_seconds)
    else:
        raise SystemExit(f"Stopped: could not download {saved['dataset']}")
    different = different_files(copy, saved["files"])
    if different:
        raise SystemExit(f"Stopped: {saved['dataset']} no longer holds the checked model. Different: {different}")
    return copy


def open_model(folder: Path, labels: list[str], device: str):
    """The model and tokenizer from a downloaded folder. Stop if the labels are in another order."""
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32)
    order = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if order != labels or json.loads((folder / DETAILS).read_text())["labels"] != labels:
        raise SystemExit(f"Stopped: the label order in {folder} is wrong")
    return model.to(device).eval(), tokenizer


def keep(
    ctx: "Context", name: str, model, tokenizer, details: dict, labels: list[str],
    questions: list[Question], answers: list[str], max_tokens: int,
) -> dict:
    """Save one trained model and check the saved copy. Returns what goes in the run record."""
    owner = ctx.backup.split("/")[0] if ctx.backup else "smoke"
    dataset = f"{owner}/modelhandoff-{ctx.config['name']}-{name}"
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / name
        model.save_pretrained(folder)
        tokenizer.save_pretrained(folder)
        write_json(folder / DETAILS, details | {"labels": labels})
        print(f"{name}: saving the model to {dataset}", flush=True)
        copy, saved = store(ctx.models, dataset, folder)
    loaded, its_tokenizer = open_model(copy, labels, ctx.device)
    again = train.predict(loaded, its_tokenizer, [q.text for q in questions], labels, max_tokens, ctx.device)
    changed = sum(a != b for a, b in zip(answers, again, strict=True))
    if changed:
        raise SystemExit(f"Stopped: the saved copy of {name} changed {changed} of {len(answers)} rehearsal answers")
    shutil.rmtree(copy, ignore_errors=True)
    print(f"{name}: the saved copy gives the same {len(answers)} rehearsal answers", flush=True)
    return saved
