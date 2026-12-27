"""Run the owned-model test one stage at a time.

    python -m modelhandoff.owned --smoke    every step with canned answers, on a laptop CPU
    python -m modelhandoff.owned prepare    clean and split the data
    python -m modelhandoff.owned check      Kaggle: check the machine, backup, Ollama and GPU
    python -m modelhandoff.owned compare    Kaggle: time the models, score the prompts, choose
    python -m modelhandoff.owned record     Kaggle: record the chosen model's answers
    python -m modelhandoff.owned train      Kaggle: train everything that is due
    python -m modelhandoff.owned rehearse   Kaggle: practice exam and the chance of a pass
    python -m modelhandoff.owned all        Kaggle: record, train, both again if due, rehearse

Each stage skips what is already saved, so it can be run again after a session ends.

Answers are saved in small batches, each in its own file, and never asked for twice.
Nothing here can score the exam: that stage hasn't been written.
"""

import argparse
import copy
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from modelhandoff import backup, clinc, environment, exam, newmodel, ollama, prompts, rehearsal, weights
from modelhandoff.clinc import OUT_OF_SCOPE
from modelhandoff.data import Example, Question, sha256
from modelhandoff.run import ROOT, code_version, read_json, write_json

MILESTONE_1_BACKUP = "modelhandoff-results"  # saving here would replace milestone 1's file


@dataclass
class Context:
    config: dict
    results: Path
    old_model: ollama.Ollama | ollama.Canned
    raw_data: Path = ROOT / "data/raw"
    device: str = "cpu"
    smoke: bool = False
    backup: str | None = None  # a private Kaggle dataset, separate from milestone 1's
    models: weights.Kaggle | weights.LocalFolder = field(default_factory=weights.Kaggle)
    cleaned: tuple[clinc.Splits, dict] | None = None  # kept in memory, because cleaning is slow


def back_up(ctx: Context) -> None:
    if ctx.backup:
        backup.save(ctx.results, ctx.backup)


# ---------- data ----------


def load_splits(ctx: Context) -> clinc.Splits:
    d = ctx.config["data"]
    ctx.cleaned = ctx.cleaned or clinc.split(clinc.read_file(d, ctx.raw_data), d)
    made, removed = ctx.cleaned
    path = ctx.results / "splits.json"
    now = {"data": d, "removed": removed, "ids": clinc.ids(made)}
    if not path.exists():
        write_json(path, now)
    elif json.loads(path.read_text()) != now:
        raise SystemExit("Stopped: the splits differ from the saved ones, which answers may already use")
    if ctx.smoke:
        s = ctx.config["smoke"]
        return clinc.Splits(prompt=made.prompt[: s["prompt_questions"]],
                            rehearsal=made.rehearsal[: s["rehearsal_questions"]], spare=[],
                            recorded=made.recorded[: s["recorded_questions"]],
                            later=made.later[: s["later_questions"]])
    return made


def prepare(ctx: Context) -> None:
    made = load_splits(ctx)
    print("Split sizes:", {name: len(ids) for name, ids in clinc.ids(made).items()})


# ---------- asking the old model ----------


def short_name(model: dict) -> str:
    return model["name"].replace(":", "-")


def setup(ctx: Context, model: dict, prompt_name: str, prompt: str) -> dict:
    """Everything that could change an answer. It is saved with every batch."""
    return {"model": model["name"], "fingerprint": model["fingerprint"], **ctx.old_model.describe(),
            "options": ctx.config["old_model"]["options"], "prompt": prompt_name,
            "prompt_sha256": sha256(prompt.encode())}


def saved_answers(ctx: Context, run: str, now: dict) -> tuple[dict[str, dict], int]:
    """Answers saved so far, by question id, and the number of files they are in."""
    done: dict[str, dict] = {}
    files = sorted((ctx.results / "answers" / run).glob("*.json"))
    for path in files:
        saved = json.loads(path.read_text())
        if saved["setup"] != now:
            raise SystemExit(f"Stopped: {run} was started with a different setup.\n"
                             f"Then: {saved['setup']}\nNow:  {now}")
        done |= {a["id"]: a for a in saved["answers"]}
    return done, len(files)


def ask_all(
    ctx: Context, run: str, model: dict, prompt_name: str, prompt: str,
    questions: list[Example] | list[Question], labels: set[str],
) -> dict[str, dict]:
    """Answer every question once, saving a batch at a time. Returns answers by question id."""
    now = setup(ctx, model, prompt_name, prompt)
    done, files = saved_answers(ctx, run, now)
    left = [q for q in questions if q.id not in done]
    if done:
        print(f"{run}: {len(done)} answers already saved, {len(left)} left")
    if left:
        ctx.old_model.load(model)
    size = ctx.config["old_model"]["batch"]
    for number, start in enumerate(range(0, len(left), size), start=files):
        batch = []
        for q in left[start : start + size]:
            reply = ctx.old_model.ask(model["name"], prompt, q.text)
            batch.append({"id": q.id, "answer": prompts.read_answer(reply.text, labels), "raw": reply.text,
                          "seconds": round(reply.seconds, 4), "prompt_tokens": reply.prompt_tokens,
                          "output_tokens": reply.output_tokens})
        # A model that slipped onto the CPU stops here, before its answers are saved.
        placement = ctx.old_model.confirm_gpu(model["name"])
        write_json(ctx.results / "answers" / run / f"{number:04d}.json",
                   {"setup": now, "code": code_version(), "placement": placement, "answers": batch})
        done |= {a["id"]: a for a in batch}
        back_up(ctx)
        print(f"{run}: {len(done)} of {len(questions)}, "
              f"{statistics.median(a['seconds'] for a in batch):.2f}s per question", flush=True)
    return {q.id: done[q.id] for q in questions}


# ---------- choosing the old model ----------


def summarize_timing(asked: list[tuple[float, float]], window: float) -> dict:
    """`asked` has (start, seconds) for each question. Compare the first and last minutes."""
    end = max(start + seconds for start, seconds in asked)
    first = statistics.median(s for start, s in asked if start < window)
    last = statistics.median(s for start, s in asked if start + s > end - window)
    ordered = sorted(s for _, s in asked)
    return {
        "questions": len(asked), "minutes": round(end / 60, 2),
        "median_first_window": round(first, 4), "median_last_window": round(last, 4),
        "slower_median": round(max(first, last), 4),
        "slowest_5_percent": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 4),
    }


def time_model(
    ctx: Context, model: dict, prompt_name: str, prompt: str, questions: list[Example],
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Ask without a break for at least 10 minutes. The answers are not kept or scored."""
    path = ctx.results / "timing" / f"{short_name(model)}.json"
    now = setup(ctx, model, prompt_name, prompt)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["setup"] != now:
            raise SystemExit(f"Stopped: {path.name} was timed with a different setup")
        return saved
    rules = ctx.config["old_model"]["timing"]
    ctx.old_model.load(model)
    for q in questions[: rules["warm_up"]]:
        ctx.old_model.ask(model["name"], prompt, q.text)
    asked: list[tuple[float, float]] = []
    started = clock()
    while (at := clock() - started) < rules["seconds"]:
        q = questions[(rules["warm_up"] + len(asked)) % len(questions)]
        ctx.old_model.ask(model["name"], prompt, q.text)
        asked.append((at, clock() - started - at))
    record = {"setup": now, "code": code_version(), "placement": ctx.old_model.confirm_gpu(model["name"]),
              **summarize_timing(asked, rules["window_seconds"])}
    write_json(path, record)
    back_up(ctx)
    print(f"{model['name']}: {record['slower_median']}s per question", flush=True)
    return record


def score_prompt(answers: dict[str, dict], questions: list[Example]) -> dict:
    right = {q.id: answers[q.id]["answer"] == q.label for q in questions}
    inside = [q.id for q in questions if q.label != OUT_OF_SCOPE]
    outside = [q.id for q in questions if q.label == OUT_OF_SCOPE]
    return {
        "questions": len(questions), "right": sum(right.values()),
        "in_scope_questions": len(inside), "in_scope_right": sum(right[i] for i in inside),
        "out_of_scope_questions": len(outside), "out_of_scope_right": sum(right[i] for i in outside),
        "invalid": sum(answers[q.id]["answer"] == exam.INVALID for q in questions),
    }


def choose(
    timings: dict[str, dict], scores: dict[str, dict[str, dict]], max_median: float, rules: dict
) -> tuple[str | None, str | None, list[str]]:
    """Apply the rule in docs/DECISIONS.md. Prompts must be listed shortest first."""
    notes, best = [], {}
    for model, timing in timings.items():
        if timing["slower_median"] > max_median:
            notes.append(f"{model} is out: {timing['slower_median']}s is over {max_median}s")
            continue
        allowed = {}
        for prompt, s in scores[model].items():
            if s["invalid"] * 100 > rules["max_invalid_percent"] * s["questions"]:
                notes.append(f"{model} with {prompt} is out: {s['invalid']} invalid answers")
            else:
                allowed[prompt] = s
        if not allowed:
            continue
        prompt = max(allowed, key=lambda p: allowed[p]["right"])  # the first of equals, so the shorter
        s = allowed[prompt]
        if s["in_scope_right"] * 100 < rules["min_in_scope_percent"] * s["in_scope_questions"]:
            notes.append(f"{model} is out: its best prompt gets under {rules['min_in_scope_percent']}% in scope")
            continue
        best[model] = (prompt, s)
    if not best:
        return None, None, [*notes, "No model is left. Stop and decide what to do."]
    top = max(s["right"] for _, s in best.values())
    close = [m for m, (_, s) in best.items()
             if (top - s["right"]) * 100 <= rules["close_points"] * s["questions"]]
    model = min(close, key=lambda m: (timings[m]["slower_median"], -best[m][1]["right"]))
    if len(close) > 1:
        notes.append(f"Within {rules['close_points']} points of the best: {', '.join(close)}. The fastest wins.")
    return model, best[model][0], notes


def compare(ctx: Context) -> None:
    """Time every model, score every prompt, and apply the rule for choosing."""
    old = ctx.config["old_model"]
    written = prompts.load()
    texts, labels = prompts.build(written), set(prompts.all_labels(written))
    questions = load_splits(ctx).prompt
    longest = list(texts)[-1]
    ctx.old_model.start()
    timings, scores = {}, {}
    for model in old["candidates"]:
        name = model["name"]
        timings[name] = time_model(ctx, model, longest, texts[longest], questions)
        if timings[name]["slower_median"] > old["timing"]["max_median_seconds"]:
            continue
        scores[name] = {
            prompt: score_prompt(
                ask_all(ctx, f"prompt-{short_name(model)}-{prompt}", model, prompt, text, questions, labels),
                questions)
            for prompt, text in texts.items()
        }
    name, prompt, notes = choose(timings, scores, old["timing"]["max_median_seconds"], old["choice"])
    changed = None
    if name:
        model = next(m for m in old["candidates"] if m["name"] == name)
        again = questions[: old["repeat_check"]]
        first = ask_all(ctx, f"prompt-{short_name(model)}-{prompt}", model, prompt, texts[prompt], questions, labels)
        second = ask_all(ctx, f"repeat-{short_name(model)}-{prompt}", model, prompt, texts[prompt], again, labels)
        changed = sum(first[q.id]["answer"] != second[q.id]["answer"] for q in again)
    write_json(ctx.results / "choice.json", {
        "model": name, "prompt": prompt, "notes": notes, "timings": timings, "scores": scores,
        "repeat_check": {"questions": old["repeat_check"], "changed": changed},
        "prompt_file_sha256": sha256(prompts.FILE.read_bytes()),
    })
    (ctx.results / "comparison.md").write_text(comparison(ctx))
    back_up(ctx)
    print("\n" + comparison(ctx))
    ctx.old_model.stop()


def comparison(ctx: Context) -> str:
    """The tables to read before anything is recorded."""
    c = read_json(ctx.results / "choice.json", "compare")

    def share(right: int, total: int) -> str:
        return f"{100 * right / total:.1f}%" if total else "none"

    lines = ["# Choosing the old model", ""]
    if ctx.smoke:
        lines += ["**SMOKE TEST. Canned answers, so these numbers mean nothing.**", ""]
    lines += ["## Timing", "", "| Model | Hardware | Questions | Minutes | First 2 min | Last 2 min "
              "| Slower one | Slowest 5% | Layers on GPU |", "|---|---|---|---|---|---|---|---|---|"]
    for name, t in c["timings"].items():
        hardware = ", ".join(t["setup"]["gpus"]) or "none"
        lines.append(f"| {name} | {hardware} | {t['questions']} | {t['minutes']} | {t['median_first_window']:.2f}s "
                     f"| {t['median_last_window']:.2f}s | {t['slower_median']:.2f}s | {t['slowest_5_percent']:.2f}s "
                     f"| {t['placement'].get('layers_on_gpu', 'none')} |")
    lines += ["", "## Prompt scores", "", "| Model | Prompt | All | In scope | Out of scope | Invalid |",
              "|---|---|---|---|---|---|"]
    for name, by_prompt in c["scores"].items():
        for prompt, s in by_prompt.items():
            lines.append(f"| {name} | {prompt} | {share(s['right'], s['questions'])} "
                         f"| {share(s['in_scope_right'], s['in_scope_questions'])} "
                         f"| {share(s['out_of_scope_right'], s['out_of_scope_questions'])} | {s['invalid']} |")
    lines += ["", "## Choice", "", f"**{c['model']} with the {c['prompt']} prompt**" if c["model"] else "**None**", ""]
    lines += [f"- {note}" for note in c["notes"]]
    if c["model"]:
        r = c["repeat_check"]
        lines.append(f"- Asked again, {r['changed']} of {r['questions']} answers changed")
    return "\n".join(lines) + "\n"


# ---------- recording the chosen model ----------


@dataclass(frozen=True)
class Chosen:
    model: dict
    prompt_name: str
    prompt: str
    labels: list[str]
    setup: dict  # what its answers in `compare` were made with


def read_choice(ctx: Context) -> Chosen:
    """The old model and prompt from choice.json. Stop if they aren't the frozen ones."""
    choice = read_json(ctx.results / "choice.json", "compare")
    if not choice["model"]:
        raise SystemExit("Stopped: compare chose no model")
    model = next(m for m in ctx.config["old_model"]["candidates"] if m["name"] == choice["model"])
    run = f"prompt-{short_name(model)}-{choice['prompt']}"
    setup = read_json(ctx.results / "answers" / run / "0000.json", "compare")["setup"]
    written = prompts.load()
    text = prompts.build(written)[choice["prompt"]]
    found = setup | {"model": choice["model"], "prompt": choice["prompt"]}
    frozen = ctx.config["old_model"]["frozen"]
    now = {"model": model["name"], "fingerprint": model["fingerprint"], "prompt": choice["prompt"],
           "prompt_sha256": sha256(text.encode()), "options": ctx.config["old_model"]["options"]}
    if not ctx.smoke:
        now["ollama"] = ctx.config["old_model"]["ollama"]["version"]
        different = [k for k in frozen if frozen[k] != found[k]]
        if different:
            raise SystemExit(f"Stopped: choice.json differs from the frozen choice in {different}")
    different = [k for k in now if now[k] != setup[k]]
    if different:
        raise SystemExit(f"Stopped: the settings changed since compare, in {different}")
    return Chosen(model, choice["prompt"], text, prompts.all_labels(written), setup)


def finished(ctx: Context, chosen: Chosen, run: str, questions: list) -> dict[str, str] | None:
    """The chosen model's answers, or None if any question is still waiting."""
    done, _ = saved_answers(ctx, run, chosen.setup)
    if any(q.id not in done for q in questions):
        return None
    return {q.id: done[q.id]["answer"] for q in questions}


def record(ctx: Context) -> None:
    """Ask the chosen model the rehearsal and recorded questions, and the later ones if they're due."""
    parts, chosen = load_splits(ctx), read_choice(ctx)
    now = setup(ctx, chosen.model, chosen.prompt_name, chosen.prompt)
    if now != chosen.setup:
        raise SystemExit(f"Stopped: this machine or Ollama differs from compare.\n"
                         f"Then: {chosen.setup}\nNow:  {now}")
    due = {"rehearsal": parts.rehearsal, "record": parts.recorded}
    if newmodel.improvement_due(ctx):
        due["record-later"] = parts.later
    waiting = [run for run, questions in due.items() if finished(ctx, chosen, run, questions) is None]
    if waiting:
        ctx.old_model.start()
    for run in waiting:
        ask_all(ctx, run, chosen.model, chosen.prompt_name, chosen.prompt, due[run], set(chosen.labels))
    ctx.old_model.stop()
    back_up(ctx)  # in case the last save of an earlier session failed
    for run, questions in due.items():
        answers = finished(ctx, chosen, run, questions)
        print(f"{run}: {len(answers)} answers, {list(answers.values()).count(exam.INVALID)} invalid")
    print("Recording is finished. Next stage: train")


# ---------- the new model ----------


def answers_or_stop(ctx: Context, chosen: Chosen, run: str, questions: list) -> dict[str, str]:
    answers = finished(ctx, chosen, run, questions)
    if answers is None:
        raise SystemExit(f"Stopped: {run} isn't finished. Run `record` first.")
    return answers


def train_all(ctx: Context) -> None:
    """Train everything that is due. No label from the dataset is passed on from here."""
    ctx.old_model.free_gpu()
    parts, chosen = load_splits(ctx), read_choice(ctx)
    unlabeled = [Question(q.id, q.text) for q in parts.rehearsal]
    old = answers_or_stop(ctx, chosen, "rehearsal", parts.rehearsal)
    recorded = answers_or_stop(ctx, chosen, "record", parts.recorded)
    job = newmodel.Job(ctx, chosen.labels, unlabeled, old)
    if not newmodel.train_first(job, parts.recorded, recorded):
        print("Training is finished. Next stage: rehearse")
        return
    later = finished(ctx, chosen, "record-later", parts.later)
    if later is None:
        print("The planned improvement is due. Next stages: record, then train again")
        return
    newmodel.train_again(job, parts.recorded + parts.later, recorded | later)
    back_up(ctx)  # in case the last save of an earlier session failed
    print("Training is finished. Next stage: rehearse")


def rehearse(ctx: Context) -> None:
    """The practice exam. The first use of rehearsal labels for the new model."""
    parts, chosen = load_splits(ctx), read_choice(ctx)
    old = answers_or_stop(ctx, chosen, "rehearsal", parts.rehearsal)
    found = rehearsal.run(ctx, parts.rehearsal, old, groups(ctx.config, prompts.load()))
    write_json(ctx.results / "rehearsal.json", found)
    text = rehearsal.report(found, ctx.smoke)
    (ctx.results / "rehearsal.md").write_text(text)
    back_up(ctx)
    print("\n" + text)
    print("Stopped here. The exam is still closed, and the code to open it hasn't been written.")


def run_all(ctx: Context, run: Callable[[str], None]) -> None:
    """Every stage from recording to the rehearsal, then stop. Finished work is skipped inside each one."""
    run("record")
    run("train")
    if newmodel.improvement_due(ctx):
        run("record")
        run("train")
    run("rehearse")


def in_its_own_process(backup_name: str) -> Callable[[str], None]:
    """Each stage gets a new process, so training can't leave the GPU full for Ollama."""

    def run(stage: str) -> None:
        print(f"\n===== {stage} =====", flush=True)
        done = subprocess.run([sys.executable, "-u", "-m", "modelhandoff.owned", stage, "--backup", backup_name])
        if done.returncode:
            raise SystemExit(f"Stopped in {stage}. The reason is above. Running `all` again goes on from there.")

    return run


# ---------- checking Kaggle ----------


def check(ctx: Context, create_backup: bool) -> None:
    """Prove that the machine, the backup and Ollama work before any real question is asked."""
    here = environment.describe()
    print(json.dumps(here, indent=1))
    if environment.problems(here):
        raise SystemExit("\n".join(["This machine can't do real runs:", *environment.problems(here)]))
    if not ctx.backup:
        raise SystemExit("Stopped: give a private dataset with --backup")
    if backup.restore(ctx.results, ctx.backup, may_be_new=create_backup) is None:
        print("No backup yet, so making one", flush=True)
        write_json(ctx.results / "machine_check.json", here)
        back_up(ctx)
        backup.restore(ctx.results, ctx.backup, may_be_new=False)
    write_json(ctx.results / "machine_check.json", here)
    back_up(ctx)  # a second save, because updating a dataset can fail where creating one worked
    print("The backup can be read and updated")

    ctx.old_model.start()
    written = prompts.load()
    prompt = list(prompts.build(written).values())[0]
    model = ctx.config["old_model"]["candidates"][0]
    print("GPU:", ctx.old_model.load(model))
    for question in ("what's the weather like", "please transfer 20 dollars to my savings", "who won the 1950 world cup"):
        reply = ctx.old_model.ask(model["name"], prompt, question)  # made up here, not from the dataset
        print(f"{question!r} -> {reply.text!r} in {reply.seconds:.2f}s, {reply.prompt_tokens} prompt tokens")
    print("GPU:", ctx.old_model.confirm_gpu(model["name"]))
    ctx.old_model.stop()
    print("Kaggle is ready for compare")


# ---------- smoke test ----------


def canned_replies(tuning: list[Example], labels: list[str]) -> Callable[[str, str, str], str]:
    """Made-up answers, the same every time: often right on tuning questions, sometimes invalid."""
    known = {e.text: e.label for e in tuning}

    def reply(model: str, prompt: str, question: str) -> str:
        luck = int(hashlib.sha256(f"{model}{prompt}{question}".encode()).hexdigest(), 16)
        if luck % 50 == 0:
            return "I'm not sure."
        if question in known and luck % 10:
            return f' "{known[question].upper()}". '
        return labels[luck % len(labels)]

    return reply


def smoke(ctx: Context) -> None:
    """Every step with canned answers and a barely trained classifier. Not a real result."""
    started = time.time()
    parts = load_splits(ctx)
    written = prompts.load()
    labels = prompts.all_labels(written)
    ctx.old_model = ollama.Canned(canned_replies(parts.prompt + parts.rehearsal, labels))
    compare(ctx)

    with tempfile.TemporaryDirectory() as folder:
        ctx.models = weights.LocalFolder(Path(folder))
        run_all(ctx, lambda stage: STAGES[stage](ctx))
    print(f"Smoke test finished in {time.time() - started:.0f}s. Its numbers mean nothing.")


def groups(config: dict, written: dict) -> dict[str, set[str]]:
    """Each required group's labels."""
    areas = prompts.area_labels(written)
    return {
        name: {i for area in g.get("areas", []) for i in areas[area]} | set(g.get("answers", []))
        for name, g in config["verdict"]["required_groups"].items()
    }


# ---------- command line ----------


def smoke_config(config: dict) -> dict:
    config = copy.deepcopy(config)
    s = config["smoke"]
    config["old_model"] |= {key: s[key] for key in ("batch", "timing", "repeat_check")}
    config["new_model"] |= {key: s[key] for key in (
        "learning_rates", "other_seeds", "smaller_sizes", "improvement_points")}
    config["new_model"]["training"]["max_steps"] = s["max_steps"]
    config["rehearsal"]["draws"] = s["draws"]
    return config


STAGES = {"prepare": prepare, "compare": compare, "record": record, "train": train_all, "rehearse": rehearse}
KAGGLE_STAGES = ("compare", "record", "train", "rehearse", "all")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("stage", nargs="?", choices=["check", *STAGES, "all"])
    parser.add_argument("--smoke", action="store_true", help="every step with canned answers")
    parser.add_argument("--backup", help="private Kaggle dataset to restore from and save to")
    parser.add_argument("--create-backup", action="store_true", help="check: allow a new, empty backup")
    args = parser.parse_args()
    if args.smoke == bool(args.stage):
        parser.error("give one stage, or --smoke on its own")
    config = yaml.safe_load((ROOT / "configs/clinc150.yaml").read_text())
    if args.smoke:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        smoke(Context(smoke_config(config), ROOT / "results/smoke" / f"clinc150-{stamp}",
                      ollama.Canned(lambda *_: ""), smoke=True))
        return
    ctx = Context(config, ROOT / "results" / config["name"], ollama.Ollama(config["old_model"]),
                  backup=args.backup)
    if ctx.backup and ctx.backup.split("/")[-1] == MILESTONE_1_BACKUP:
        raise SystemExit(f"Stopped: {ctx.backup} holds milestone 1's results. Use a new dataset name.")
    if args.stage == "check":
        check(ctx, args.create_backup)
        return
    if args.stage in KAGGLE_STAGES and environment.where() != "kaggle":
        raise SystemExit("Stopped: this stage runs only on Kaggle, never on this computer")
    if args.stage == "all":
        if not ctx.backup:
            raise SystemExit("Stopped: give --backup")
        run_all(ctx, in_its_own_process(ctx.backup))
        return
    if args.stage in KAGGLE_STAGES:
        if environment.problems(environment.describe()) or not ctx.backup:
            raise SystemExit("Stopped: run check first, and give --backup")
        ctx.device = "cuda"
    if ctx.backup:
        print(f"Restored {backup.restore(ctx.results, ctx.backup, may_be_new=False)} files")
    STAGES[args.stage](ctx)


if __name__ == "__main__":
    main()
