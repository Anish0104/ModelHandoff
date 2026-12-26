"""The practice exam, and the chance that the real one ends in a pass. Rules: docs/DECISIONS.md.

It uses the rehearsal questions only. Every setting is fixed before this runs.
"""

import shutil
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np

from modelhandoff import exam, newmodel, weights
from modelhandoff.clinc import OUT_OF_SCOPE
from modelhandoff.data import Example
from modelhandoff.run import read_json

if TYPE_CHECKING:
    from modelhandoff.owned import Context

Answers = Mapping[str, str]
RESULTS = (exam.FULL_PASS, exam.UNPROVEN, exam.NOT_ENOUGH, exam.FAIL)


def chance_of_results(
    old: Answers, new: Answers, truth: Mapping[str, str], groups: Mapping[str, set[str]],
    margin: float, group_margin: float, exam_mix: dict[str, int], draws: int, seed: int, allow_for_doubt: bool,
) -> dict:
    """Draw many pretend exams from the rehearsal and judge each one by the real rules."""
    members = {name: exam.in_group(old, new, labels) for name, labels in groups.items()}
    rng = np.random.default_rng(seed)
    parts = ["overall", *groups]
    counts = np.zeros((draws, len(parts), 3), dtype=int)  # questions, old only, new only
    for kind, size in exam_mix.items():
        ids = [i for i in old if (truth[i] == OUT_OF_SCOPE) == (kind == "out_of_scope")]
        if not ids:
            raise ValueError(f"The rehearsal has no questions of the kind {kind}")
        # Questions that affect the verdict in the same way are counted together.
        kinds = Counter((*(i in members[g] for g in groups), old[i] == truth[i] != new[i],
                         new[i] == truth[i] != old[i]) for i in ids)
        shares = np.array(list(kinds.values())) / len(ids)
        if allow_for_doubt:  # another rehearsal of this size could have gone differently
            shares = rng.multinomial(len(ids), shares, size=draws) / len(ids)
        drawn = rng.multinomial(size, shares, size=draws)
        for column, (*inside, old_only, new_only) in enumerate(kinds):
            for part, belongs in enumerate([True, *inside]):
                if belongs:
                    counts[:, part] += drawn[:, [column]] * np.array([1, old_only, new_only])

    passed, results = Counter(), Counter()
    for one_exam in counts.tolist():
        judged = [exam.judge(old_only, new_only, questions, margin if part == 0 else group_margin)
                  for part, (questions, old_only, new_only) in enumerate(one_exam)]
        passed.update(name for name, p in zip(parts, judged) if p.result == exam.PASS)
        results[exam.combine(judged[0], dict(zip(groups, judged[1:]))).result] += 1
    return {"pass": {name: passed[name] / draws for name in parts},
            "result": {name: results[name] / draws for name in RESULTS}}


def share(count: int, total: int) -> float | None:
    return count / total if total else None


def practice(old: Answers, new: Answers, truth: Mapping[str, str], groups: Mapping[str, set[str]],
             config: dict) -> dict:
    """One model's practice exam, by both scorers, and its expected chances."""
    v, r = config["verdict"], config["rehearsal"]
    rules = groups, v["margin_points"], v["group_margin_points"]
    verdict = exam.score_all(old, new, truth, *rules)
    short, asked = exam.score_disagreements(old, new, truth.__getitem__, *rules)
    if short != verdict:
        raise SystemExit("The two scorers disagree, so one has a bug")
    outside = {i for i in old if truth[i] == OUT_OF_SCOPE}
    kinds = {"all": set(old), "in_scope": set(old) - outside, "out_of_scope": outside}
    chances = {name: chance_of_results(old, new, truth, *rules, r["exam_mix"], r["draws"], r["seed"], doubt)
               for name, doubt in (("rates_taken_as_exact", False), ("allowing_for_doubt", True))}
    return {
        "verdict": asdict(verdict), "labels_the_short_scorer_used": asked,
        "by_true_kind": {name: {
            "questions": len(ids),
            "disagreement": share(sum(old[i] != new[i] for i in ids), len(ids)),
            "old_accuracy": share(sum(old[i] == truth[i] for i in ids), len(ids)),
            "new_accuracy": share(sum(new[i] == truth[i] for i in ids), len(ids)),
        } for name, ids in kinds.items()},
        "missed_by_a_router": {name: exam.missed_by_a_router(old, new, labels) for name, labels in groups.items()},
        "chance": chances,
    }


def run(ctx: "Context", questions: list[Example], old: Answers, groups: Mapping[str, set[str]]) -> dict:
    growth = read_json(ctx.results / "growth.json", "train")
    settings = read_json(ctx.results / "settings.json", "train")

    def saved(name: str) -> dict:
        record = read_json(ctx.results / "runs" / f"{name}.json", "train")
        if set(record["rehearsal"]) != set(old):
            raise SystemExit(f"Stopped: {name} answered other questions than the old model")
        return record

    names = newmodel.official_names(ctx)
    runs = {role: saved(name) for role, name in names.items()}
    exam_models = {}
    for role, record in runs.items():
        if not record.get("saved_model"):
            raise SystemExit(f"Stopped: {names[role]} has no saved model")
        shutil.rmtree(weights.fetch(ctx.models, record["saved_model"]), ignore_errors=True)
        exam_models[role] = {"run": names[role], **record["saved_model"]}
        print(f"{names[role]}: the saved model still has the right hashes", flush=True)
    truth = {q.id: q.label for q in questions}
    new = ctx.config["new_model"]
    curve = {size["questions"]: [saved(f"size{size['questions']}-s{s}") for s in size["seeds"]]
             for size in new["smaller_sizes"]}
    first = [saved(f"official-s{s}") for s in newmodel.seeds(ctx)]
    curve[first[0]["recorded_questions"]] = first
    if growth["improvement_due"]:
        final = [r for role, r in runs.items() if role != "bad model"]
        curve[final[0]["recorded_questions"]] = final
    pilot, again = saved(settings["pilot_run"])["rehearsal"], first[0]["rehearsal"]
    return {
        "smoke": ctx.smoke, "settings": settings, "growth": growth,
        "agreement_by_size": {size: [newmodel.agreed(r, old) / len(old) for r in records]
                              for size, records in curve.items()},
        "changed_when_trained_twice": sum(pilot[i] != again[i] for i in again),
        "old_model_invalid": list(old.values()).count(exam.INVALID),
        "exam_models": exam_models,
        "draws": ctx.config["rehearsal"]["draws"],
        "models": {role: {"run": names[role], "status": r["status"], "trained_on": r["trained_on"],
                          **practice(old, r["rehearsal"], truth, groups, ctx.config)}
                   for role, r in runs.items()},
    }


def report(found: dict, smoke: bool) -> str:
    """Plain tables. The first model listed is the official one."""

    def percent(value: float | None) -> str:
        return "none" if value is None else f"{100 * value:.1f}%"

    def points(value: float | None) -> str:
        return "none" if value is None else f"{100 * value:+.1f}"

    def table(head: list[str], rows: list[list]) -> list[str]:
        return ["", *("| " + " | ".join(map(str, row)) + " |" for row in [head, ["---"] * len(head), *rows]), ""]

    official, models = next(iter(found["models"])), found["models"]
    best, growth = models[official], found["growth"]
    lines = ["# Rehearsal: the practice exam", ""]
    if smoke:
        lines += ["**SMOKE TEST. Canned answers, so these numbers mean nothing.**", ""]
    lines += [f"The official model is {official}: {found['settings']['model']} at a learning rate of "
              f"{found['settings']['learning_rate']}, trained on {best['trained_on']} recorded answers.",
              "", "## Expected chance on the real exam", "",
              f"From {found['draws']} pretend exams with the real exam's mix of questions. "
              "Trust the first column of figures: it allows for the rehearsal being small."]
    doubt, exact = best["chance"]["allowing_for_doubt"], best["chance"]["rates_taken_as_exact"]
    lines += table(["Official model", "Chance", "If the rehearsal's rates were exact"],
                   [[f"Pass: {n}", percent(p), percent(exact["pass"][n])] for n, p in doubt["pass"].items()]
                   + [[f"Result: {n}", percent(p), percent(exact["result"][n])] for n, p in doubt["result"].items()])
    lines += ["## Disagreement with the old model"]
    lines += table(["Questions", "Count", "Disagreement", "Old model right", "New model right"],
                   [[kind, k["questions"], percent(k["disagreement"]), percent(k["old_accuracy"]),
                     percent(k["new_accuracy"])] for kind, k in best["by_true_kind"].items()])
    lines += ["## Practice exam", "", "Gaps are new minus old, in points. The rehearsal is small, so "
              "\"not enough data\" here says little about the real exam."]
    lines += table(["Model", "Part", "Questions", "Only old right", "Only new right", "Gap", "95% range", "Result"], [
        [role, part, p["questions"], p["old_only"], p["new_only"], points(p["gap"]),
         f"{points(p['low'])} to {points(p['high'])}", p["result"]]
        for role, m in models.items()
        for part, p in {"overall": m["verdict"]["overall"], **m["verdict"]["groups"]}.items()])
    lines += table(["Model", "Practice result", "Chance the real exam fails it"],
                   [[role, m["verdict"]["result"], percent(m["chance"]["allowing_for_doubt"]["result"][exam.FAIL])]
                    for role, m in models.items()])
    lines += ["## Models the exam will use", "", "Just downloaded and checked. The exam must load exactly "
              "these versions and never retrain."]
    lines += table(["Model", "Private dataset", "Version", "Weights (SHA-256)"], [
        [role, m["dataset"], m["version"] or "newest",
         ", ".join(h[:12] + "…" for f, h in m["files"].items() if f.endswith(".safetensors"))]
        for role, m in found["exam_models"].items()])
    lines += ["## Agreement by number of recorded questions"]
    lines += table(["Recorded questions", "Mean", "Each seed"],
                   [[size, percent(sum(a) / len(a)), ", ".join(map(percent, a))]
                    for size, a in found["agreement_by_size"].items()])
    lines += [
        f"- Planned improvement: {'used' if growth['improvement_due'] else 'not triggered'}. It needed a rise of "
        f"{growth['needed_points']} points and the rise was "
        f"{points(growth['agreement_full'] - growth['agreement_smaller'])}.",
        f"- Both scorers agree. The short one used {best['labels_the_short_scorer_used']} of "
        f"{best['by_true_kind']['all']['questions']} labels.",
        f"- Training the same setup twice changed {found['changed_when_trained_twice']} answers.",
        f"- Invalid answers from the old model: {found['old_model_invalid']}.",
        *(f"- A router would miss {percent(m)} of the old model's answers in {name}."
          for name, m in best["missed_by_a_router"].items()),
        "", "## Limits", "",
        f"- Only {best['by_true_kind']['out_of_scope']['questions']} rehearsal questions are out of scope, so "
        "that group's chance is rough.",
        "- A kind of mistake that never appears in the rehearsal counts as impossible.",
        "- The settings were picked on these questions, which flatters the new model slightly.",
        "- The old model is an open LLM standing in for a rented one.",
    ]
    return "\n".join(lines) + "\n"
