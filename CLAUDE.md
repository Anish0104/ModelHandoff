# ModelHandoff

ModelHandoff moves a narrow AI task from a rented model to a small open model the user owns, and shows with evidence that quality held up. The full plan is in `docs/PRD.md`.

## Current scope: milestone 2 only

Milestone 1 is finished and failed: reusing an old model's failures did not cut the training examples needed. Failure reuse is dropped. See `results/banking77/report.md`.

Build the owned-model test and nothing else. It answers one question:

> Can a small classifier trained only on an old model's recorded answers match that old model on CLINC150, within 3 points overall and 5 points in each required group?

Do not build the proxy, command-line tool, AWS code, dashboard or website. AWS comes next only if the new model passes overall and no required group fails. A group with "not enough data" is unproven and stays on the old model. Never call that a full pass. If a task seems to need one of these, stop and ask.

## The experiment

1. The old model is a free open LLM with a fixed prompt, run through Ollama on Kaggle's free GPU. It stands in for a rented model; say so in results.
2. The published CLINC150 test split, including out-of-scope questions, is the locked exam.
3. Choose the old model and its prompt on tuning data only, then freeze them.
4. Record the old model's answers on training questions. Train the new model only on those answers, never on true labels.
5. Both models answer the same exam, scored once. The verdict uses a paired 95% range, with a 3-point margin overall and 5 points for each required group.
6. A deliberately bad model must fail the same exam.
7. The verdict from checking only disagreements must match the verdict from all true labels.
8. Report speed and computing cost per 1,000 requests for both models, timed on the same GPU type.
9. Write the groups, the bad model and every rule in `docs/DECISIONS.md` before any score is seen.

## Rules for honest results

- Never use the locked test set to choose a model, prompt, size or setting. Score it once, at the end.
- True labels of training questions are never loaded by training code.
- Remove near-duplicates between training, tuning and test data, and log how many were removed.
- Save every run's settings, seed, data hashes and scores to `results/`, including failed and disappointing runs.
- Report the mean and the spread across seeds, never only the best seed.
- If the idea doesn't work, say so plainly. A negative result is a valid result.
- Never invent, estimate or fill in a number that didn't come from a run.

## Cost: $0

- No paid APIs, paid GPUs or cloud accounts. Do not add code that needs an API key.
- Heavy training and every LLM run on Kaggle or Colab. Never download or run an LLM on the laptop. Everything else must run on a laptop.
- Every training script needs a `--smoke` mode that finishes on a laptop CPU in a few minutes with a tiny sample.
- Keep models small enough to train on one free GPU. Check each model's license before using it and record it.

## Code

- Python with type hints. Keep it simple: plain functions, config files, no framework of our own.
- Layout: `src/modelhandoff/` for code, `configs/` for run settings, `notebooks/` for one thin Kaggle notebook, `tests/`, `results/`, `docs/`.
- Notebooks only call code in `src/`. No logic lives in a notebook.
- Use pytest. The data splits, the answer recorder and the scoring code must have tests before any real training run.
- Fix all random seeds.
- Do not commit datasets, model weights or secrets.

## Working style

- Plan first. Show the plan and wait for approval before creating files.
- Work in small steps, one commit per step, with tests passing.
- Explain any ML choice in plain words, because I need to defend it in interviews.
- When something is unclear, ask. Record decisions and their reasons in `docs/DECISIONS.md`.
- Git commits carry only my name. Add no co-author line and no tool attribution to commits or pull requests.
- Ask before pushing to GitHub.
