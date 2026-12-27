"""The old model's three prompts, and the rule for reading its answers."""

from pathlib import Path

import yaml

from modelhandoff.clinc import OUT_OF_SCOPE
from modelhandoff.exam import INVALID

FILE = Path(__file__).resolve().parents[2] / "configs/clinc150_prompts.yaml"
QUOTES = "\"'`“”‘’"
END_PUNCTUATION = ".,!?;:"


def load(path: Path = FILE) -> dict:
    return yaml.safe_load(path.read_text())


def area_labels(settings: dict) -> dict[str, list[str]]:
    return {area: list(intents) for area, intents in settings["areas"].items()}


def all_labels(settings: dict) -> list[str]:
    """The 150 intents and out_of_scope, in alphabetical order."""
    return sorted([i for intents in settings["areas"].values() for i in intents] + [OUT_OF_SCOPE])


def build(settings: dict) -> dict[str, str]:
    """The three prompts, shortest first. The question is sent separately, after the prompt."""
    descriptions = {i: d for intents in settings["areas"].values() for i, d in intents.items()}
    descriptions[OUT_OF_SCOPE] = "none of the other labels fits"
    lists = {
        "labels": ", ".join(all_labels(settings)),
        "areas": "\n".join([f"{area}: {', '.join(intents)}"
                            for area, intents in settings["areas"].items()] + [f"other: {OUT_OF_SCOPE}"]),
        "descriptions": "\n".join(f"{label}: {descriptions[label]}" for label in all_labels(settings)),
    }
    made = {name: f"{settings['opening']}\n\nLabels:\n{text}" for name, text in lists.items()}
    return dict(sorted(made.items(), key=lambda item: len(item[1])))


def read_answer(raw: str, labels: set[str]) -> str:
    """Fix only capitals, spaces, quote marks and end punctuation. Anything else is invalid."""
    text = raw.lower().strip()
    while text and (text[0] in QUOTES or text[-1] in QUOTES + END_PUNCTUATION):
        text = (text[1:] if text[0] in QUOTES else text[:-1]).strip()
    text = "_".join(text.split())
    return text if text in labels else INVALID
