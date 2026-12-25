"""Download and read Banking77.

The locked test set has two doors. `load_test_questions` gives ids and texts and drops
the labels; duplicate removal and training use this one. `load_test_labels` gives the
labels, and refuses to open until the choices are frozen. Only final scoring calls it.
"""

import csv
import hashlib
import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    label: str


@dataclass(frozen=True)
class Question:
    """A test question. It has no label field, so a label can't be passed along by mistake."""

    id: str
    text: str


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def fetch(base_url: str, name: str, expected_sha256: str, folder: Path) -> Path:
    """Return the local file, downloading it if needed. Fail if its contents changed."""
    path = folder / f"{name}.csv"
    if not path.exists():
        with urllib.request.urlopen(f"{base_url}/{name}.csv", timeout=60) as response:
            content = response.read()
        if sha256(content) != expected_sha256:
            raise ValueError(f"Downloaded {name}.csv does not match its expected hash")
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if sha256(path.read_bytes()) != expected_sha256:
        raise ValueError(f"{path} does not match its expected hash")
    return path


def read_examples(path: Path, prefix: str) -> list[Example]:
    text = path.read_bytes().decode("utf-8")
    rows = csv.DictReader(io.StringIO(text, newline=""))
    return [Example(f"{prefix}-{i:05d}", row["text"], row["category"]) for i, row in enumerate(rows)]


def load_train(data_config: dict, folder: Path) -> list[Example]:
    path = fetch(data_config["base_url"], "train", data_config["train_sha256"], folder)
    return read_examples(path, "train")


def load_test_questions(data_config: dict, folder: Path) -> list[Question]:
    """Test questions without their labels."""
    path = fetch(data_config["base_url"], "test", data_config["test_sha256"], folder)
    return [Question(e.id, e.text) for e in read_examples(path, "test")]


def load_test_labels(data_config: dict, folder: Path, frozen: Path) -> dict[str, str]:
    """Published label for each test question id. Refuses to open before `frozen` exists."""
    if not frozen.exists():
        raise PermissionError("Test labels stay closed until the choices are frozen")
    path = fetch(data_config["base_url"], "test", data_config["test_sha256"], folder)
    return {e.id: e.label for e in read_examples(path, "test")}
