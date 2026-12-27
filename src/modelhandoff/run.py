"""Run the carry-over test one stage at a time.

    python -m modelhandoff.run --smoke         whole path, tiny, on a laptop CPU
    python -m modelhandoff.run check           is this machine allowed to do real runs?
    python -m modelhandoff.run prepare         clean and split the data
    python -m modelhandoff.run pilot           pick a learning rate for each model
    python -m modelhandoff.run train-a         train A, then stop and show 50 of its failures
    python -m modelhandoff.run show-failures   show those failures again
    python -m modelhandoff.run train-b --top-size 1400 [--seeds 0]
    python -m modelhandoff.run freeze          fix the blend and reference size
    python -m modelhandoff.run score-test      score the locked test set, once
    python -m modelhandoff.run report          rebuild the report from saved answers

Finished runs are skipped, so a stage can be restarted after a session ends. No trained
weights are kept: each run saves its answers, by question id, before the model is dropped.
"""

import argparse
import copy
import gc
import json
import math
import random
import subprocess
import time
import traceback
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import torch
import yaml

from modelhandoff import backup, data, dedup, environment, sampler, scoring, splits, train
from modelhandoff.data import Example, Question

ROOT = Path(__file__).resolve().parents[2]
RANDOM = 0.0  # the random arm is a blend with no failures


@dataclass
class Context:
    config: dict
    results: Path
    raw_data: Path = ROOT / "data/raw"
    device: str = "cpu"
    smoke: bool = False
    backup: str | None = None  # a private Kaggle dataset, such as "name/modelhandoff-results"


# ---------- files ----------


def write_json(path: Path, content: dict) -> None:
    """Write to a temporary file first, so a stopped session can't leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_json(path: Path, made_by: str) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run `{made_by}` first.")
    return json.loads(path.read_text())


def code_version() -> str:
    """The git commit. A copy made for Kaggle has no git history, so it carries a file instead."""
    note = ROOT / "CODE_VERSION"
    if note.exists():
        return note.read_text().strip()

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    changed = git("status", "--porcelain", "--", "src", "configs")
    return (git("rev-parse", "HEAD") or "unknown") + (" with uncommitted changes" if changed else "")


def training_code() -> str:
    """Hash of the code that decides what B trains on and how."""
    folder = Path(__file__).parent
    return data.sha256(b"".join((folder / f).read_bytes() for f in ("train.py", "sampler.py")))


def back_up(ctx: Context) -> None:
    if ctx.backup:
        backup.save(ctx.results, ctx.backup)


# ---------- data ----------


def prepare(ctx: Context) -> None:
    d = ctx.config["data"]
    cleaned = dedup.clean(
        data.load_train(d, ctx.raw_data),
        [q.text for q in data.load_test_questions(d, ctx.raw_data)],
        d["near_duplicate_threshold"],
    )
    made = splits.make_splits(
        cleaned.kept, d["tuning_per_intent"], d["pool1_per_intent"], d["split_seed"]
    )
    parts = {"tuning": made.tuning, "pool1": made.pool1, "pool2": made.pool2}
    made_now = {
        "data": d,
        "removed": {
            "same_text_different_labels": cleaned.conflicting_labels,
            "close_to_a_test_question": cleaned.matched_test,
            "close_to_another_training_row": cleaned.matched_train,
        },
        "sizes": {name: len(part) for name, part in parts.items()},
        "ids": {name: [e.id for e in part] for name, part in parts.items()},
    }
    path = ctx.results / "splits.json"
    if path.exists() and json.loads(path.read_text()) != made_now:
        raise SystemExit("New splits would differ from the saved ones, which runs may already use")
    write_json(path, made_now)
    print("Split sizes:", {name: len(part) for name, part in parts.items()})


def full_splits(ctx: Context) -> splits.Splits:
    saved = read_json(ctx.results / "splits.json", "prepare")
    if saved["data"] != ctx.config["data"]:
        raise SystemExit("The data settings changed after the splits were made")
    by_id = {e.id: e for e in data.load_train(ctx.config["data"], ctx.raw_data)}
    return splits.Splits(**{name: [by_id[i] for i in ids] for name, ids in saved["ids"].items()})


def load_splits(ctx: Context) -> splits.Splits:
    parts = full_splits(ctx)
    if not ctx.smoke:
        return parts
    s = ctx.config["smoke"]
    per_intent = ctx.config["data"]["pool1_per_intent"]
    small_a = [e for i, e in enumerate(parts.pool1) if i % per_intent < s["a_per_intent"]]
    tuning_step = len(parts.tuning) // s["tuning_limit"]
    pool2_step = len(parts.pool2) // s["pool2_limit"]
    return splits.Splits(
        tuning=parts.tuning[::tuning_step][: s["tuning_limit"]],
        pool1=small_a,
        pool2=parts.pool2[::pool2_step][: s["pool2_limit"]],
    )


def stand_in_test(ctx: Context) -> list[Example]:
    """The smoke test's pretend test set: tuning questions that its tuning set doesn't use."""
    tuning = full_splits(ctx).tuning
    limit = ctx.config["smoke"]["tuning_limit"]
    return tuning[1 :: len(tuning) // limit][:limit]


def test_questions(ctx: Context) -> list[Question]:
    """What the final exam asks, without the answers."""
    if ctx.smoke:
        return [Question(e.id, e.text) for e in stand_in_test(ctx)]
    return data.load_test_questions(ctx.config["data"], ctx.raw_data)


def final_labels(ctx: Context) -> dict[str, str]:
    """The answers to the final exam. Only final scoring may call this."""
    if ctx.smoke:
        return {e.id: e.label for e in stand_in_test(ctx)}
    return data.load_test_labels(ctx.config["data"], ctx.raw_data, ctx.results / "frozen.json")


# ---------- one training run ----------


def accuracy(answers: dict[str, str], examples: list[Example]) -> float:
    return sum(answers[e.id] == e.label for e in examples) / len(examples)


def check_same_setup(ctx: Context, new: dict) -> None:
    """Every run of model B must match the others in machine, versions, code and settings.

    `new` may hold only some of these. Learning rates are compared outside the pilot,
    which tries several on purpose.
    """
    for path in sorted((ctx.results / "runs").glob("*.json")):
        earlier = json.loads(path.read_text())
        if earlier["model_key"] != "b":
            continue
        compared = ["environment", "training_code", "model", "training", "data_hashes"]
        if earlier["stage"] == new.get("stage") == "train-b":
            compared.append("learning_rate")
        for key in compared:
            if key in new and new[key] != earlier[key]:
                raise SystemExit(f"Stopped: {key} differs from the run {path.stem}.\n"
                                 f"Then: {earlier[key]}\nNow:  {new[key]}")


def check_finished_run(saved: dict, expected: dict) -> None:
    """A finished run may be reused only if it was made the way this one would be."""
    for key, value in expected.items():
        if saved[key] != value:
            raise SystemExit(f"Stopped: the finished run {saved['name']} was made with a different {key}")


def run_name(share: float, size: int, seed: int) -> str:
    arm = "random" if share == RANDOM else f"blend{round(share * 100)}"
    return f"b-{arm}-n{size}-s{seed}"


def run_once(
    ctx: Context,
    name: str,
    model_key: str,
    examples: list[Example],
    labels: list[str],
    learning_rate: float,
    seed: int,
    predict_on: dict[str, list[Example]],
    notes: dict,
) -> dict:
    """Train one model, save its settings and answers, and return the saved record."""
    path = ctx.results / "runs" / f"{name}.json"
    settings = ctx.config["training"]
    model_settings = ctx.config["models"][model_key]
    plan = {
        "name": name,
        "model_key": model_key,
        "model": model_settings,
        "seed": seed,
        "learning_rate": learning_rate,
        "training": settings,
        "data_hashes": {k: ctx.config["data"][k] for k in ("train_sha256", "test_sha256")},
        "examples": len(examples),
        "intents_seen": len({e.label for e in examples}),
        **notes,
        "smoke": ctx.smoke,
        "training_ids": [e.id for e in examples],
    }
    if path.exists():
        saved = json.loads(path.read_text())
        check_finished_run(saved, plan)
        print(f"{name}: already done")
        return saved

    here = environment.describe()
    if not ctx.smoke and environment.problems(here):
        raise SystemExit("\n".join(["This machine can't do real runs:", *environment.problems(here)]))
    record = plan | {
        "code": code_version(),
        "training_code": training_code(),
        "device": ctx.device,
        "environment": here,
    }
    if model_key == "b":
        check_same_setup(ctx, record)
    started = time.time()
    try:
        tokenizer = train.load_tokenizer(model_settings)
        trained = train.train(
            model_settings, tokenizer, [e.text for e in examples], [e.label for e in examples],
            labels, learning_rate, settings, seed, ctx.device,
        )
        record["status"] = "diverged" if trained.diverged else "finished"
        record |= {
            "steps": trained.steps, "skipped_steps": trained.skipped_steps,
            "training_seconds": round(trained.seconds, 1),
            # JSON has no way to write "not a number", so a broken loss is saved as null.
            "first_loss": trained.first_loss if math.isfinite(trained.first_loss) else None,
            "last_loss": trained.last_loss if math.isfinite(trained.last_loss) else None,
        }
        # Test answers are saved but not scored here: this code never sees the test labels.
        record["predictions"] = {
            part: dict(zip([q.id for q in items], train.predict(
                trained.model, tokenizer, [q.text for q in items], labels,
                settings["max_tokens"], ctx.device,
            )))
            for part, items in {**predict_on, "test": test_questions(ctx)}.items()
        }
        record["accuracy"] = {
            part: accuracy(record["predictions"][part], items) for part, items in predict_on.items()
        }
    except Exception:
        # A crash has no score, so it may be retried, but the crash itself stays on record.
        record |= {"status": "crashed", "error": traceback.format_exc()}
        write_json(ctx.results / "crashes" / f"{name}-{int(time.time())}.json", record)
        try:
            back_up(ctx)
        except SystemExit as failed:
            print(failed)  # the crash itself matters more
        raise
    record["total_seconds"] = round(time.time() - started, 1)
    write_json(path, record)
    back_up(ctx)
    print(f"{name}: {record['status']}, tuning {record['accuracy']['tuning']:.4f}, "
          f"{record['steps']} steps, {record['total_seconds']}s", flush=True)
    del trained
    gc.collect()
    if ctx.device == "cuda":
        torch.cuda.empty_cache()
    return record


def all_intents(parts: splits.Splits) -> list[str]:
    return sorted({e.label for e in parts.pool1})


# ---------- stages ----------


def check(ctx: Context, create_backup: bool = False) -> None:
    """Say what this machine has, and stop if real runs aren't allowed on it."""
    here = environment.describe()
    print(json.dumps(here, indent=1))
    if environment.problems(here):
        raise SystemExit("\n".join(["This machine can't do real runs:", *environment.problems(here)]))
    if ctx.backup:
        added = backup.restore(ctx.results, ctx.backup, may_be_new=create_backup)
        if added is None:
            print("No backup yet, so making one", flush=True)
            write_json(ctx.results / "machine_check.json", here)
            back_up(ctx)
            # Some people report that Kaggle takes a first upload and refuses the second. So
            # read the new backup here, and let the save below prove that updating works too.
            backup.restore(ctx.results, ctx.backup, may_be_new=False)
        else:
            print(f"Restored {added} files")
    check_same_setup(ctx, {"environment": here, "training_code": training_code()})
    if ctx.backup:
        write_json(ctx.results / "machine_check.json", here)
        back_up(ctx)  # proves that saving works before any time is spent training
        print("The backup can be read and updated")
    print("This machine can do real runs")


def pilot(ctx: Context) -> None:
    """Pick each model's learning rate. B is tuned on random data only."""
    parts = load_splits(ctx)
    p = ctx.config["pilot"]
    pool2 = {e.id: e for e in parts.pool2}
    b_ids = sampler.sample(list(pool2), [], p["b_size"], RANDOM, p["seed"])
    training = {"a": parts.pool1, "b": [pool2[i] for i in b_ids]}
    chosen = {}
    for key, examples in training.items():
        scores = {}
        for rate in p["learning_rates"]:
            record = run_once(
                ctx, f"pilot-{key}-lr{rate:.0e}", key, examples, all_intents(parts), rate, p["seed"],
                {"tuning": parts.tuning}, {"stage": "pilot"},
            )
            scores[rate] = record["accuracy"]["tuning"]
        chosen[key] = min(scores, key=lambda rate: (-scores[rate], rate))
        print(f"Model {key.upper()}: tuning accuracy by learning rate {scores}, chose {chosen[key]}")
    write_json(ctx.results / "learning_rates.json", chosen)
    back_up(ctx)


def learning_rate(ctx: Context, key: str) -> float:
    if ctx.smoke:
        return ctx.config["smoke"]["learning_rate"]
    return read_json(ctx.results / "learning_rates.json", "pilot")[key]


def seeds(ctx: Context) -> list[int]:
    return ctx.config["smoke"]["seeds"] if ctx.smoke else ctx.config["experiment"]["seeds"]


def shares(ctx: Context) -> list[float]:
    return ctx.config["smoke" if ctx.smoke else "experiment"]["failure_shares"]


def train_a(ctx: Context) -> None:
    """Train A once per seed, save its failures on pool 2, and check there are enough."""
    parts = load_splits(ctx)
    failures: dict[int, list[str]] = {}
    error_rates = []
    totals = Counter(e.label for e in parts.pool2)
    for seed in seeds(ctx):
        record = run_once(
            ctx, f"a-s{seed}", "a", parts.pool1, all_intents(parts), learning_rate(ctx, "a"), seed,
            {"tuning": parts.tuning, "pool2": parts.pool2}, {"stage": "train-a"},
        )
        answers = record["predictions"]["pool2"]
        wrong = [e for e in parts.pool2 if answers[e.id] != e.label]
        failures[seed] = [e.id for e in wrong]
        missed = Counter(e.label for e in wrong)
        error_rates.append({intent: missed[intent] / totals[intent] for intent in totals})

    pool2_ids = [e.id for e in parts.pool2]
    if ctx.smoke:
        sizes = ctx.config["smoke"]["sizes"]
    else:
        e = ctx.config["experiment"]
        top = sampler.largest_top_size(pool2_ids, failures, shares(ctx), e["top_size"])
        sizes = sampler.size_ladder(top, e["number_of_sizes"])
    write_json(ctx.results / "failures.json", {
        "failure_counts": {seed: len(ids) for seed, ids in failures.items()},
        "pool2_size": len(pool2_ids),
        "sizes": sizes,
        "weakest_intents": scoring.weakest_intents(
            error_rates, ctx.config["verdict"]["weakest_intents"]),
        "failure_ids": failures,
        "review_ids": review_sample(failures[seeds(ctx)[0]]),
    })
    back_up(ctx)
    print(f"A's failures per seed: { {s: len(f) for s, f in failures.items()} } of {len(pool2_ids)}")
    print(f"Training sizes for B: {sizes}")
    show_failures(ctx)
    print("\nStopped here so a person can read these failures. Nothing is removed or relabeled.")
    if not ctx.smoke:
        print(f"To go on: python -m modelhandoff.run train-b --top-size {sizes[-1]}")


def review_sample(failure_ids: list[str], count: int = 50) -> list[str]:
    """A fixed random sample of failures for a person to read."""
    ids = sorted(failure_ids)
    return random.Random("review").sample(ids, min(count, len(ids)))


def show_failures(ctx: Context) -> None:
    """Print the sample. It goes to the screen only, so no dataset text enters the results."""
    found = read_json(ctx.results / "failures.json", "train-a")
    seed = seeds(ctx)[0]
    answers = read_json(ctx.results / "runs" / f"a-s{seed}.json", "train-a")["predictions"]["pool2"]
    by_id = {e.id: e for e in load_splits(ctx).pool2}
    print(f"\n{len(found['review_ids'])} random failures of model A, seed {seed}\n")
    print("| # | Id | Text | Published label | A's answer |\n|---|---|---|---|---|")
    for number, i in enumerate(found["review_ids"], start=1):
        text = " ".join(by_id[i].text.split()).replace("|", "/")
        print(f"| {number} | {i} | {text} | {by_id[i].label} | {answers[i]} |")


def train_b(ctx: Context, top_size: int, only_seeds: list[int] | None) -> None:
    """Train B on every arm and size."""
    found = read_json(ctx.results / "failures.json", "train-a")
    if top_size != found["sizes"][-1]:
        raise SystemExit(f"A's failures support a top size of {found['sizes'][-1]}, not {top_size}")
    chosen_seeds = seeds(ctx) if only_seeds is None else only_seeds
    if not chosen_seeds or not set(chosen_seeds) <= set(seeds(ctx)):
        raise SystemExit(f"Seeds must come from {seeds(ctx)}")
    parts = load_splits(ctx)
    pool2 = {e.id: e for e in parts.pool2}
    for seed in chosen_seeds:
        failures = found["failure_ids"][str(seed)]
        failure_set = set(failures)
        for size in found["sizes"]:
            for share in [RANDOM, *shares(ctx)]:
                ids = sampler.sample(list(pool2), failures, size, share, seed)
                run_once(
                    ctx, run_name(share, size, seed), "b", [pool2[i] for i in ids],
                    all_intents(parts), learning_rate(ctx, "b"), seed, {"tuning": parts.tuning},
                    {
                        "stage": "train-b", "failure_share": share,
                        "drawn_from_failures": sampler.failures_wanted(size, share),
                        "failures_in_total": len(failure_set & set(ids)),
                    },
                )


def scored_runs(ctx: Context, sizes: list[int], blends: list[float]) -> list[str]:
    """Names of A's runs, and B's runs on random data and the given blends."""
    return [f"a-s{seed}" for seed in seeds(ctx)] + [
        run_name(share, size, seed)
        for share in [RANDOM, *blends] for size in sizes for seed in seeds(ctx)
    ]


def load_answers(ctx: Context, name: str, part: str, ids: list[str]) -> list[str]:
    """One run's answers in the order of `ids`. Every question must have an answer."""
    answers = read_json(ctx.results / "runs" / f"{name}.json", "train-b")["predictions"][part]
    if set(answers) != set(ids):
        raise SystemExit(f"{name} did not answer exactly the {part} questions")
    return [answers[i] for i in ids]


def mark_arm(ctx: Context, share: float, sizes: list[int], part: str, truth: dict[str, str]) -> dict:
    """Right or wrong for one arm: size -> one row per seed, one column per question."""
    ids = list(truth)
    return {
        size: scoring.mark(
            [load_answers(ctx, run_name(share, size, seed), part, ids) for seed in seeds(ctx)],
            list(truth.values()),
        )
        for size in sizes
    }


def make_choices(ctx: Context) -> dict:
    found = read_json(ctx.results / "failures.json", "train-a")
    truth = {e.id: e.label for e in load_splits(ctx).tuning}
    scores = {share: mark_arm(ctx, share, found["sizes"], "tuning", truth)
              for share in [RANDOM, *shares(ctx)]}
    test_ids = [q.id for q in test_questions(ctx)]
    names = scored_runs(ctx, found["sizes"], shares(ctx))
    for name in names:
        load_answers(ctx, name, "test", test_ids)  # checks that none is missing
        record = json.loads((ctx.results / "runs" / f"{name}.json").read_text())
        if record["model_key"] == "b":
            check_same_setup(ctx, record)  # results may have been merged from several sessions
    v = ctx.config["verdict"]
    weakest = found["weakest_intents"]
    return {
        "blend": scoring.choose_blend({share: scores[share] for share in shares(ctx)}),
        "reference_size": scoring.choose_reference_size(scores[RANDOM]),
        "sizes": found["sizes"],
        "max_group_drop_points": v["max_group_drop_points"],
        "groups": {
            **v["groups"],
            "weakest_for_a": weakest,
            "ordinary_requests": [
                i for i in all_intents(load_splits(ctx)) if i not in weakest
            ],
        },
        "tuning_accuracy": {
            str(share): {str(size): scoring.accuracy(c) for size, c in by_size.items()}
            for share, by_size in scores.items()
        },
        # Hashes of every run, so no answer can change after this point.
        "runs": {n: data.sha256((ctx.results / "runs" / f"{n}.json").read_bytes()) for n in names},
    }


def freeze(ctx: Context) -> None:
    """Fix every choice before the test set is opened."""
    path = ctx.results / "frozen.json"
    if path.exists():
        raise SystemExit("The choices are already frozen")
    choices = make_choices(ctx)
    write_json(path, choices)
    print(f"Frozen: blend {choices['blend']}, reference size {choices['reference_size']}")


def score_test(ctx: Context) -> None:
    """Open the test labels once, and score A, the random arm and the chosen blend together."""
    path = ctx.results / "test_scored.json"
    if path.exists():
        raise SystemExit("The test set has already been scored. It is scored once.")
    check_frozen(ctx)
    write_json(path, {
        "smoke": ctx.smoke, "code": code_version(),
        "scored_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "frozen_sha256": data.sha256((ctx.results / "frozen.json").read_bytes()),
    })
    report(ctx)


def check_frozen(ctx: Context) -> dict:
    """The frozen choices, after making sure they still follow from the saved runs."""
    frozen = read_json(ctx.results / "frozen.json", "freeze")
    if frozen != json.loads(json.dumps(make_choices(ctx))):
        raise SystemExit("The frozen choices no longer match the saved runs")
    return frozen


def report(ctx: Context) -> None:
    """Work out the verdict and tables by joining saved answers to the labels by question id.

    It can be repeated after scoring. The frozen file fixes the choices and every run's
    hash, so repeating it can only give the same answer. Labels are never written out.
    """
    scored = read_json(ctx.results / "test_scored.json", "score-test")
    frozen = check_frozen(ctx)
    if scored["frozen_sha256"] != data.sha256((ctx.results / "frozen.json").read_bytes()):
        raise SystemExit("The frozen choices changed after the test set was scored")
    found = read_json(ctx.results / "failures.json", "train-a")
    sizes_of = read_json(ctx.results / "splits.json", "prepare")["sizes"]
    truth = final_labels(ctx)
    labels = list(truth.values())
    arms = {share: mark_arm(ctx, share, frozen["sizes"], "test", truth)
            for share in (RANDOM, frozen["blend"])}
    model_a = scoring.mark(
        [load_answers(ctx, f"a-s{seed}", "test", list(truth)) for seed in seeds(ctx)], labels)
    verdict = scoring.decide(
        arms[RANDOM], arms[frozen["blend"]], frozen["reference_size"], labels, frozen["groups"],
        frozen["max_group_drop_points"],
    )
    write_json(ctx.results / "verdict.json", asdict(verdict))

    def cell(correct: numpy.ndarray) -> str:
        by_seed = correct.mean(axis=1) * 100
        spread = by_seed.std(ddof=1) if len(by_seed) > 1 else 0.0
        return f"{by_seed.mean():.2f} ± {spread:.2f} ({', '.join(f'{x:.2f}' for x in by_seed)})"

    blend_name = f"{round(frozen['blend'] * 100)}% failures"
    lines = ["# Banking77 carry-over test", ""]
    if ctx.smoke:
        lines += ["**SMOKE TEST. These scores mean nothing and use tuning data, not the test set.**", ""]
    lines += [
        f"**Verdict: {verdict.result}.** {'. '.join(verdict.reasons)}.", "",
        f"- Reference: random at {verdict.reference_size} examples, {verdict.target * 100:.2f}%",
    ]
    if verdict.matched_size is None:
        lines.append("- The blend did not reach it at any size")
    else:
        def points(values) -> str:
            return ", ".join(f"{v * 100:+.2f}" for v in values)

        lines += [
            f"- Blend reaches it at {verdict.matched_size} examples, "
            f"a saving of {verdict.saving * 100:.0f}% in training examples",
            f"- Blend minus random at its best size, by seed: {points(verdict.seed_differences)} points "
            f"(95% range for the mean: {points(verdict.difference_range)})",
            f"- Blend minus random at the same {verdict.matched_size} examples, by seed: "
            f"{points(verdict.same_size_differences)} points "
            f"(95% range for the mean: {points(verdict.same_size_range)})",
            f"- Larger sizes where the blend misses the target: {verdict.dips_above or 'none'}",
        ]
    lines.append(
        f"- Random's own saving under the same rule: {verdict.random_saving * 100:.0f}% "
        f"(reaches the target at {verdict.random_matched_size}; larger sizes that miss it: "
        f"{verdict.random_dips_above or 'none'})")
    lines += [
        "", "## Accuracy", "", "Mean ± standard deviation, with each seed in brackets.", "",
        f"| Training examples | Random | {blend_name} |", "|---|---|---|",
    ]
    lines += [f"| {n} | {cell(arms[RANDOM][n])} | {cell(arms[frozen['blend']][n])} |"
              for n in frozen["sizes"]]
    lines += ["", f"Model A: {cell(model_a)}"]
    if verdict.group_differences:
        lines += ["", "## Groups", "", "| Group | Blend minus random, points | Worse? |", "|---|---|---|"]
        lines += [f"| {name.replace('_', ' ')} | {d * 100:+.2f} | "
                  f"{'yes' if name in verdict.groups_worse else 'no'} |"
                  for name, d in verdict.group_differences.items()]

        lines += ["", "## Every intent", "", "Reported only. One answer moves these a lot.", "",
                  "| Intent | Random | Blend |", "|---|---|---|"]
        for intent in sorted(set(labels)):
            here = numpy.isin(labels, [intent])
            lines.append(
                f"| {intent} | {arms[RANDOM][verdict.reference_size][:, here].mean() * 100:.1f} | "
                f"{arms[frozen['blend']][verdict.matched_size][:, here].mean() * 100:.1f} |")
    lines += [
        "", "## Labels used", "",
        f"- Random at its best size: {verdict.reference_size}",
        f"- Blend: all {found['pool2_size']} pool 2 labels, because finding A's failures needs them",
        f"- Pool 1, to train A: {sizes_of['pool1']}. Tuning, for both arms: {sizes_of['tuning']}", "",
        "A saving in training examples is not a saving in labeling.", "",
    ]
    (ctx.results / "report.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))


def smoke(ctx: Context) -> None:
    """Walk through every stage with tiny settings. The test set is never scored."""
    started = time.time()
    prepare(ctx)
    train_a(ctx)
    train_b(ctx, ctx.config["smoke"]["sizes"][-1], None)
    freeze(ctx)
    score_test(ctx)
    print(f"Smoke test finished in {time.time() - started:.0f}s. Its scores mean nothing.")


def make_context(args: argparse.Namespace) -> Context:
    config = yaml.safe_load(Path(args.config).read_text())
    ctx = Context(
        config=config,
        results=ROOT / "results" / config["name"],
        device=args.device or train.pick_device(),
    )
    if args.backup and not args.smoke:
        ctx.backup = args.backup
    if args.smoke:
        # A new folder every time, so an old smoke run can't make this one skip work.
        stamp = time.strftime("%Y%m%d-%H%M%S")
        ctx.config = copy.deepcopy(config)
        ctx.config["training"]["max_steps"] = config["smoke"]["max_steps"]
        ctx.results = ROOT / "results/smoke" / stamp
        ctx.smoke = True
    return ctx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    stages = {"check": None, "prepare": prepare, "pilot": pilot, "train-a": train_a,
              "show-failures": show_failures, "train-b": None,
              "freeze": freeze, "score-test": score_test, "report": report}
    parser.add_argument("stage", nargs="?", choices=stages)
    parser.add_argument("--smoke", action="store_true", help="tiny run of every stage on a laptop")
    parser.add_argument("--config", default=str(ROOT / "configs/banking77.yaml"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--top-size", type=int, help="train-b: the largest size, confirmed by a person")
    parser.add_argument("--seeds", type=int, nargs="*", help="train-b: only these seeds")
    parser.add_argument("--backup", help="private Kaggle dataset to restore from and save to")
    parser.add_argument("--create-backup", action="store_true", help="check: allow a new, empty backup")
    args = parser.parse_args()
    if args.smoke == bool(args.stage):
        parser.error("give one stage, or --smoke on its own")
    ctx = make_context(args)
    if args.smoke:
        smoke(ctx)
        return
    if args.stage == "check":
        check(ctx, args.create_backup)
        return
    if ctx.backup:
        print(f"Restored {backup.restore(ctx.results, ctx.backup, may_be_new=False)} files")
    if args.stage == "train-b":
        if args.top_size is None:
            parser.error("train-b needs --top-size, after checking the failure counts")
        train_b(ctx, args.top_size, args.seeds)
    else:
        stages[args.stage](ctx)


if __name__ == "__main__":
    main()
