# ModelHandoff

ModelHandoff moves a narrow AI task from a rented model to a small open model the user owns, and shows with evidence that quality held up. The full plan is in `docs/PRD.md`.

## Current scope: milestone 1 only

Build the carry-over test and nothing else. It answers one question:

> When moving from small model A to a newer model B, does reusing A's failures cut the training examples needed by at least 30%?

Do not build the proxy, command-line tool, AWS code, dashboard or website until this question is answered. If a task seems to need one of these, stop and ask.

## The experiment

1. Task 1 is Banking77 (77 support intents, CC BY 4.0). Its published test split of 3,080 examples is the locked test set.
2. Task 2 is claim extraction from the tau2-bench retail chats. Start it only after task 1 runs end to end.
3. Carve a tuning set out of the training split before doing anything else.
4. Split the remaining training data into two pools that share no examples: pool 1 trains model A, pool 2 is where A's failures are found and B's training examples are drawn.
5. Train A on pool 1. Run A on pool 2 and save its failures.
6. Train B from pool 2 at several training sizes, in two arms:
   - **random:** examples drawn at random
   - **blend:** half drawn at random, half drawn from A's failures
7. Also try blends with 25% and 75% failures. Choose the blend on the tuning set only.
8. Repeat every run with 3 seeds. Both arms use the same sizes, seeds, epochs and settings.
9. Pass means the chosen blend reaches the random arm's best score with at least 30% fewer examples, and no important group gets worse. Decide the groups and what counts as "worse" before any test score is seen, and write both in `docs/DECISIONS.md`.

Report how many labels each arm really used. Finding A's failures needs labels for pool 2, so a saving in training examples is not automatically a saving in labeling. Never describe one as the other.

## Rules for honest results

- Never use the locked test set to choose a model, blend, size or setting. Score it once, at the end.
- Remove near-duplicates between training, tuning and test data, and log how many were removed.
- Save every run's settings, seed, data hashes and scores to `results/`, including failed and disappointing runs.
- Report the mean and the spread across seeds, never only the best seed.
- If the idea doesn't work, say so plainly. A negative result is a valid result.
- Never invent, estimate or fill in a number that didn't come from a run.

## Cost: $0

- No paid APIs, paid GPUs or cloud accounts. Do not add code that needs an API key.
- Heavy training runs on Kaggle or Colab. Everything else must run on a laptop.
- Every training script needs a `--smoke` mode that finishes on a laptop CPU in a few minutes with a tiny sample.
- Keep models small enough to train on one free GPU. Check each model's license before using it and record it.

## Code

- Python with type hints. Keep it simple: plain functions, config files, no framework of our own.
- Layout: `src/modelhandoff/` for code, `configs/` for run settings, `notebooks/` for one thin Kaggle notebook, `tests/`, `results/`, `docs/`.
- Notebooks only call code in `src/`. No logic lives in a notebook.
- Use pytest. The data splits, the blend sampler and the scoring code must have tests before any real training run.
- Fix all random seeds.
- Do not commit datasets, model weights or secrets.

## Working style

- Plan first. Show the plan and wait for approval before creating files.
- Work in small steps, one commit per step, with tests passing.
- Explain any ML choice in plain words, because I need to defend it in interviews.
- When something is unclear, ask. Record decisions and their reasons in `docs/DECISIONS.md`.
- Git commits carry only my name. Add no co-author line and no tool attribution to commits or pull requests.
- Ask before pushing to GitHub.
