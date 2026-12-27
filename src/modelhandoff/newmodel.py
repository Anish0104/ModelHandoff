"""Train the new model from the old model's recorded answers. Rules: docs/DECISIONS.md.

No label from the dataset reaches this file: questions arrive without one, and every choice
uses agreement with the old model. Each run saves its answers to the rehearsal questions,
and a finished run is never repeated. The official seeds and the bad model are also saved,
and their runs count as finished only once the saved copy is checked.
"""

import gc
import json
import math
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from modelhandoff import environment, train, weights
from modelhandoff.data import Question, sha256
from modelhandoff.exam import INVALID
from modelhandoff.run import back_up, code_version, write_json

if TYPE_CHECKING:
    from modelhandoff.owned import Context


@dataclass
class Job:
    """What every run needs."""

    ctx: "Context"
    labels: list[str]
    rehearsal: list[Question]
    old: dict[str, str]  # the old model's rehearsal answers


def write_once(path: Path, content: dict) -> None:
    """Save a decision. Making it again must give the same one."""
    if path.exists():
        if json.loads(path.read_text()) != content:
            raise SystemExit(f"Stopped: {path.name} was already decided, and now it would differ")
        return
    write_json(path, content)


def lessons(questions: list[Question], recorded: dict[str, str], blind_to: list[str]) -> list[tuple[str, str]]:
    """(question, old model's answer) pairs, without invalid answers and the bad model's blind spots."""
    skipped = {INVALID, *blind_to}
    return [(q.text, recorded[q.id]) for q in questions if recorded[q.id] not in skipped]


def agreed(record: dict, old: dict[str, str]) -> int:
    """Rehearsal questions where the new model gives the old model's answer."""
    return sum(record["rehearsal"][i] == answer for i, answer in old.items())


def training_code() -> str:
    return sha256((Path(__file__).parent / "train.py").read_bytes())


def check_same_setup(ctx: "Context", new: dict) -> None:
    """Runs are only comparable if the machine, versions, training code and settings are the same."""
    for path in sorted((ctx.results / "runs").glob("*.json")):
        earlier = json.loads(path.read_text())
        for key in ("environment", "training_code", "training", "data_sha256"):
            if new[key] != earlier[key]:
                raise SystemExit(f"Stopped: {key} differs from the run {path.stem}.\n"
                                 f"Then: {earlier[key]}\nNow:  {new[key]}")


def run_once(
    job: Job, name: str, model_key: str, rate: float, seed: int,
    questions: list[Question], recorded: dict[str, str], blind_to: list[str] = (), keep: bool = False,
) -> dict:
    """Train one model, save its settings and rehearsal answers, and return the saved record."""
    ctx = job.ctx
    settings, model = ctx.config["new_model"]["training"], ctx.config["new_model"]["models"][model_key]
    pairs = lessons(questions, recorded, blind_to)
    plan = {
        "name": name, "model_key": model_key, "model": model, "learning_rate": rate, "seed": seed,
        "training": settings, "data_sha256": ctx.config["data"]["sha256"], "smoke": ctx.smoke,
        "recorded_questions": len(questions), "blind_to": list(blind_to), "trained_on": len(pairs),
        "lessons_sha256": sha256(json.dumps(pairs).encode()), "model_kept": keep,
    }
    path = ctx.results / "runs" / f"{name}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        different = [key for key in plan if saved.get(key) != plan[key]]
        if different:
            raise SystemExit(f"Stopped: the finished run {name} was made with a different {different}")
        print(f"{name}: already done")
        return saved
    record = plan | {"code": code_version(), "training_code": training_code(), "device": ctx.device,
                     "environment": environment.describe()}
    check_same_setup(ctx, record)
    started = time.time()
    try:
        tokenizer = train.load_tokenizer(model)
        trained = train.train(model, tokenizer, [text for text, _ in pairs], [answer for _, answer in pairs],
                              job.labels, rate, settings, seed, ctx.device)
        guesses = train.predict(trained.model, tokenizer, [q.text for q in job.rehearsal], job.labels,
                                settings["max_tokens"], ctx.device)
        if keep:
            record["saved_model"] = weights.keep(ctx, name, trained.model, tokenizer, record, job.labels,
                                                 job.rehearsal, guesses, settings["max_tokens"])
    except (Exception, SystemExit):
        # A crash has no score, so it may be tried again, but it stays on record.
        write_json(ctx.results / "crashes" / f"{name}-{int(time.time())}.json",
                   record | {"status": "crashed", "error": traceback.format_exc()})
        try:
            back_up(ctx)
        except SystemExit as failed:
            print(failed)  # the crash itself matters more
        raise
    record |= {
        "status": "diverged" if trained.diverged else "finished",
        "steps": trained.steps, "skipped_steps": trained.skipped_steps,
        "training_seconds": round(trained.seconds, 1), "total_seconds": round(time.time() - started, 1),
        "first_loss": trained.first_loss if math.isfinite(trained.first_loss) else None,
        "last_loss": trained.last_loss if math.isfinite(trained.last_loss) else None,
        "rehearsal": {q.id: guess for q, guess in zip(job.rehearsal, guesses)},
    }
    record["agreed"] = agreed(record, job.old)
    write_json(path, record)
    back_up(ctx)
    print(f"{name}: {record['status']}, agrees on {record['agreed']} of {len(job.old)}, "
          f"{record['steps']} steps, {record['total_seconds']}s", flush=True)
    del trained
    gc.collect()
    if ctx.device == "cuda":
        torch.cuda.empty_cache()
    return record


# ---------- which runs, in which order ----------


def pick(records: list[dict]) -> dict:
    """The most agreement wins. Runs come smaller model first, then lower rate, and the first of equals wins."""
    return max(records, key=lambda r: r["agreed"] if r["status"] == "finished" else -1)


def seeds(ctx: "Context") -> list[int]:
    new = ctx.config["new_model"]
    return [new["official_seed"], *new["other_seeds"]]


def growth(smaller: list[dict], full: list[dict], rehearsal_questions: int, points: float) -> dict:
    """Did mean agreement rise by enough? Whole counts, so rounding can't decide it."""
    before, after = (sum(r["agreed"] for r in records) for records in (smaller, full))
    if len(smaller) != len(full):
        raise ValueError("Both sizes need the same number of seeds")
    asked = len(full) * rehearsal_questions
    return {"agreement_smaller": before / asked, "agreement_full": after / asked,
            "needed_points": points, "improvement_due": (after - before) * 100 >= points * asked}


def improvement_due(ctx: "Context") -> bool:
    path = ctx.results / "growth.json"
    return path.exists() and json.loads(path.read_text())["improvement_due"]


def official_names(ctx: "Context") -> dict[str, str]:
    """The runs that count: after the improvement if it was due, never the better of the two."""
    more = "-more" if improvement_due(ctx) else ""
    return {f"seed {s}": f"official{more}-s{s}" for s in seeds(ctx)} | {
        "bad model": f"bad{more}-s{ctx.config['new_model']['official_seed']}"}


def train_official(job: Job, more: str, questions: list[Question], recorded: dict[str, str]) -> list[dict]:
    """Every official seed, then the bad model, with the settings the pilot picked."""
    ctx = job.ctx
    chosen = json.loads((ctx.results / "settings.json").read_text())
    setup = chosen["model"], chosen["learning_rate"]
    made = [run_once(job, f"official{more}-s{s}", *setup, s, questions, recorded, keep=True)
            for s in seeds(ctx)]
    official_seed = ctx.config["new_model"]["official_seed"]
    run_once(job, f"bad{more}-s{official_seed}", *setup, official_seed, questions, recorded,
             ctx.config["bad_model_blind_to"], keep=True)
    return made


def train_first(job: Job, questions: list[Question], recorded: dict[str, str]) -> bool:
    """Pilot, smaller sizes, official seeds and bad model. Returns whether the improvement is due."""
    ctx, new = job.ctx, job.ctx.config["new_model"]
    pilot = [run_once(job, f"pilot-{key}-lr{rate:.0e}", key, rate, new["official_seed"], questions, recorded)
             for key in new["models"] for rate in new["learning_rates"]]
    best = pick(pilot)
    if best["status"] != "finished":
        raise SystemExit("Stopped: every pilot run broke down")
    write_once(ctx.results / "settings.json", {
        "model": best["model_key"], "learning_rate": best["learning_rate"], "pilot_run": best["name"],
        "agreed": {r["name"]: r["agreed"] for r in pilot}, "rehearsal_questions": len(job.old)})
    print(f"Pilot's pick: {best['name']}", flush=True)

    smaller = [
        [run_once(job, f"size{size['questions']}-s{s}", best["model_key"], best["learning_rate"], s,
                  questions[: size["questions"]], recorded) for s in size["seeds"]]
        for size in new["smaller_sizes"]
    ]
    full = train_official(job, "", questions, recorded)
    found = growth(smaller[-1], full, len(job.old), new["improvement_points"])
    write_once(ctx.results / "growth.json", found)
    back_up(ctx)
    print(f"Mean agreement went from {found['agreement_smaller']:.2%} to {found['agreement_full']:.2%}")
    return found["improvement_due"]


def train_again(job: Job, questions: list[Question], recorded: dict[str, str]) -> None:
    """The one planned improvement: the same settings on every recorded answer."""
    train_official(job, "-more", questions, recorded)
