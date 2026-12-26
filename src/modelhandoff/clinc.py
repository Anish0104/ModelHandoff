"""Download, clean and split CLINC150 without letting any label go where it shouldn't.

- Training questions lose their labels as the file is read.
- The exam's text is read here, by the cleaning code, and nowhere else.
- The exam's labels are not read at all. The code that scores the exam doesn't exist yet.
"""

import json
import random
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from modelhandoff.data import Example, Question, sha256
from modelhandoff.dedup import chunks, close_matches

OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True)
class Splits:
    prompt: list[Example]  # timing, and choosing the old model and its prompt
    rehearsal: list[Example]  # the new model's settings, and the practice exam
    spare: list[Example]
    recorded: list[Question]  # in random order, so the first n are a random sample
    later: list[Question]  # recorded only if the one planned improvement is triggered


def read_file(data_config: dict, folder: Path) -> dict[str, list[list[str]]]:
    """The dataset file, downloaded if needed. Fail if its contents changed."""
    path = folder / "clinc150" / f"{data_config['file']}.json"
    if not path.exists():
        with urllib.request.urlopen(f"{data_config['base_url']}/{path.name}", timeout=60) as response:
            content = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if sha256(path.read_bytes()) != data_config["sha256"]:
        raise ValueError(f"{path} does not match its expected hash")
    return json.loads(path.read_text())


def tuning_examples(content: dict) -> list[Example]:
    rows = [(text, label) for text, label in content["val"]]
    rows += [(text, OUT_OF_SCOPE) for text, _ in content["oos_val"]]
    return [Example(f"tuning-{i:05d}", text, label) for i, (text, label) in enumerate(rows)]


def training_questions(content: dict) -> tuple[list[Question], list[Question]]:
    """In-scope and out-of-scope questions. The label in each row is thrown away here."""
    texts = [text for text, _ in content["train"]]
    outside = [text for text, _ in content["oos_train"]]
    questions = [Question(f"train-{i:05d}", text) for i, text in enumerate(texts + outside)]
    return questions[: len(texts)], questions[len(texts) :]


def exam_texts(content: dict) -> list[str]:
    """For removing look-alikes only."""
    return [text for part in ("test", "oos_test") for text, _ in content[part]]


def without_matches(questions: list, texts: list[str], threshold: float) -> list:
    """Questions that don't closely match any of the texts."""
    found = close_matches([chunks(q.text) for q in questions], [chunks(t) for t in texts], threshold)
    return [q for q, matches in zip(questions, found) if len(matches) == 0]


def without_repeats(questions: list, threshold: float) -> list:
    """Keep a question unless it matches an earlier one that was itself kept."""
    own = [chunks(q.text) for q in questions]
    keep = np.zeros(len(questions), dtype=bool)
    for i, matches in enumerate(close_matches(own, own, threshold)):
        keep[i] = not keep[matches[matches < i]].any()
    return [q for q, kept in zip(questions, keep) if kept]


def split(content: dict, data_config: dict) -> tuple[Splits, dict[str, int]]:
    """Clean first, then divide. Also returns how many questions each cleaning step removed."""
    d = data_config
    threshold = d["near_duplicate_threshold"]
    exam = exam_texts(content)

    tuning_all = tuning_examples(content)
    tuning_unseen = without_matches(tuning_all, exam, threshold)
    tuning = without_repeats(tuning_unseen, threshold)

    in_scope, outside = training_questions(content)
    outside_ids = {q.id for q in outside}
    training_all = in_scope + outside
    training_unseen = without_matches(training_all, exam, threshold)
    training_new = without_matches(training_unseen, [e.text for e in tuning], threshold)
    training = without_repeats(training_new, threshold)
    removed = {
        "tuning_close_to_the_exam": len(tuning_all) - len(tuning_unseen),
        "tuning_repeats": len(tuning_unseen) - len(tuning),
        "training_close_to_the_exam": len(training_all) - len(training_unseen),
        "training_close_to_tuning": len(training_unseen) - len(training_new),
        "training_repeats": len(training_new) - len(training),
    }

    rng = random.Random(d["split_seed"])
    by_label: dict[str, list[Example]] = defaultdict(list)
    for example in tuning:
        by_label[example.label].append(example)
    parts: dict[str, list[Example]] = {"prompt": [], "rehearsal": [], "spare": []}
    for label in sorted(by_label):
        kind = "out_of_scope" if label == OUT_OF_SCOPE else "per_intent"
        for_prompt, for_rehearsal = d["prompt_set"][kind], d["rehearsal_set"][kind]
        items = by_label[label]
        if label == OUT_OF_SCOPE:
            for_rehearsal = min(for_rehearsal, len(items) - for_prompt)
        elif len(items) < for_prompt + for_rehearsal:
            raise ValueError(f"{label} has only {len(items)} tuning questions left")
        rng.shuffle(items)
        parts["prompt"] += items[:for_prompt]
        parts["rehearsal"] += items[for_prompt : for_prompt + for_rehearsal]
        parts["spare"] += items[for_prompt + for_rehearsal :]
    for items in parts.values():
        rng.shuffle(items)

    ordinary = [q for q in training if q.id not in outside_ids]
    rng.shuffle(ordinary)
    recorded = ordinary[: d["recorded_in_scope"]] + [q for q in training if q.id in outside_ids]
    rng.shuffle(recorded)
    return Splits(**parts, recorded=recorded, later=ordinary[d["recorded_in_scope"] :]), removed


def ids(splits: Splits) -> dict[str, list[str]]:
    return {f.name: [q.id for q in getattr(splits, f.name)] for f in fields(splits)}
