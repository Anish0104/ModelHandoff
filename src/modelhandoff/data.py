"""Download and read Banking77.

The locked test set has two doors. `load_test_texts` gives the questions only,
which is all that duplicate removal needs. `load_locked_test` also gives the
labels, and only the final scoring step may call it.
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


def load_locked_test(data_config: dict, folder: Path) -> list[Example]:
    """The test set with labels. Only final scoring may call this."""
    path = fetch(data_config["base_url"], "test", data_config["test_sha256"], folder)
    return read_examples(path, "test")


def load_test_texts(data_config: dict, folder: Path) -> list[str]:
    """Test questions without labels, for removing look-alikes from training data."""
    return [example.text for example in load_locked_test(data_config, folder)]
