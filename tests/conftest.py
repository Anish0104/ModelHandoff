from pathlib import Path

import pytest
import yaml

from modelhandoff import data, dedup, splits

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def config():
    return yaml.safe_load((ROOT / "configs/banking77.yaml").read_text())


@pytest.fixture(scope="session")
def raw_folder():
    return ROOT / "data/raw"


@pytest.fixture(scope="session")
def train(config, raw_folder):
    return data.load_train(config["data"], raw_folder)


@pytest.fixture(scope="session")
def test_texts(config, raw_folder):
    return [q.text for q in data.load_test_questions(config["data"], raw_folder)]


@pytest.fixture(scope="session")
def cleaned(config, train, test_texts):
    return dedup.clean(train, test_texts, config["data"]["near_duplicate_threshold"])


@pytest.fixture(scope="session")
def real_splits(config, cleaned):
    d = config["data"]
    return splits.make_splits(
        cleaned.kept, d["tuning_per_intent"], d["pool1_per_intent"], d["split_seed"]
    )
