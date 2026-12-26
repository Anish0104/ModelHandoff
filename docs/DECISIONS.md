# Decisions

Rules for the Banking77 carry-over test. Everything down to "Added later" was fixed on Dec 25, 2026, before any model was trained and before any test score was seen.

## Question

When moving from small model A to a newer model B, does reusing A's failures cut the training examples needed by at least 30%?

## Data

| Set | Examples | Per intent |
|---|---|---|
| Locked test (published) | 3,080 | 40 |
| Tuning | 770 | 10 |
| Pool 1, trains A | 770 | 10 |
| Pool 2, source of failures and B's training data | 7,274 | 12 to 157 |

- **Duplicates are removed before splitting.** Otherwise copies could land on both sides of a split. This is a small change to CLAUDE.md's order, which says to carve out the tuning set first.
- **Near-duplicate** means at least 0.7 Jaccard overlap between the sets of 3-, 4- and 5-letter chunks of the normalized text. A cutoff of 0.6 would have left one intent with only 23 examples.
- **The test file is never changed.** Matching rows are removed from the training side.
- **Pool 1 is small on purpose.** A well-trained A would make too few mistakes to study. A is therefore a modest model, and the results must say so.
- **Labels are used as published.** A [2022 paper](https://aclanthology.org/2022.insights-1.19) flagged up to 14% of the training labels as possibly wrong. A's failures will contain extra mislabeled examples. Real logs are messy too, so this is reported as a limit, not cleaned.

## Models

| | A (old) | B (newer) |
|---|---|---|
| Model | `google-bert/bert-base-uncased` | `answerdotai/ModernBERT-base` |
| Released | 2018 | December 2024 |
| Parameters | 110M | 150M |
| License | Apache 2.0 | Apache 2.0 |

They are close in size, so the comparison isn't just "a bigger model wins."

## Arms and sizes

- **Random:** examples drawn at random from pool 2.
- **Blend:** 25%, 50% or 75% of the examples drawn from A's failures, the rest drawn at random from all of pool 2.
- **Sizes:** 336, 480, 686, 980 and 1,400. Each is 30% smaller than the next (rounded down), so a 30% saving can be read directly without fitting a curve.
- **Seeds:** 0, 1 and 2. For one seed, smaller sets sit inside larger ones and the arms share random examples. This removes some luck from the comparison.
- **If A makes too few mistakes** for the largest 75% blend in any seed, the top size drops for every arm to the largest multiple of 100 that fits. The other sizes follow by the same 0.7 steps. Failures are never repeated.
- **Training is the same for every B run:** 20 epochs, batch size 16, no early stopping. B's learning rate is picked on random data, which can only favor the arm we are trying to beat.

## Choices made on the tuning set

- **Blend:** highest mean accuracy over every size except the largest, and all seeds. Ties go to 50%, then to the smaller share.
- **Reference size:** the size where the random arm has its highest mean accuracy. Ties go to the smaller size.

## Verdict, from one scoring of the test set

- **Target:** the random arm's mean accuracy at the reference size.
- **n\*:** the smallest size where the chosen blend's mean accuracy reaches the target.
- **Saving:** 1 − n\* / reference size, or "not reached."

| Verdict | Rule |
|---|---|
| Pass | Saving is at least 30%, no group gets worse, and the blend at n\* matches or beats random at the reference size in every seed |
| Inconclusive | Same, but at least one seed falls short |
| Fail | Saving under 30%, target not reached, or a group gets worse |

"Score it once" means one batch, after all choices are frozen: A, random at every size, and the chosen blend at every size.

## Important groups

- **Card safety and fraud** and **refunds and wrong charges:** 8 intents each, listed in `configs/banking77.yaml`. Mistakes here cost customers the most.
- **A's weakest:** the 10 intents with A's highest error rate on pool 2, averaged over seeds.
- **Ordinary requests:** the other 67 intents. This checks that training on failures doesn't hurt normal requests.

**"Gets worse"** means the blend at n\* is more than 3 points below random at the reference size, averaged over seeds. With about 320 questions in a group, 1 to 2 points can be luck.

Single intents are reported but don't decide the verdict. Each has only 40 test questions, so one answer moves its score by 2.5 points.

## Limits to state with any result

- It applies up to 1,400 training examples, on one dataset and one pair of models.
- Finding A's failures needs labels for all of pool 2. A saving in training examples is not a saving in labeling.
- Three seeds is few. With no real difference, all three would still favor the blend about 1 time in 8.

## Added later

### Dec 25, 2026

No model had been trained and no test score had been seen when these were added. Where they differ from the text above, these apply.

1. **Stricter pass rule.** Two checks are added to the verdict table:
   - At n\*, the blend must also beat the random arm *at the same size*, in the mean and in all 3 seeds. A tie doesn't count as beating.
   - The blend must also reach the target at every tested size above n\*.

   If only these new checks fail, the verdict is "inconclusive." The report also gives the random arm's own saving under the same rule: the smallest size where random reaches the target, and any larger sizes that miss it. *Why:* scores wobble, so random might also match its best score with 30% fewer examples. Reuse should get credit only for what it adds.
2. **A person reads A's failures before B is trained.** After model A trains, the pipeline stops and shows 50 random failures from the first seed: text, published label and A's answer. They are for marking likely label mistakes. Nothing is removed or relabeled.
3. **No trained weights are kept.** Each run saves its tuning and test answers by question ID. Training code may load test questions but never test labels. Only final scoring loads the labels, once, after the choices are frozen. Test labels are never written to a results file; tables are rebuilt by joining IDs to the downloaded dataset.
4. **Disclosure about the 0.7 cutoff.** When the near-duplicate cutoff was chosen, sample pairs of test and training questions were viewed, with a flag showing whether their labels matched. So test questions, and a hint of their labels, influenced a data-cleaning choice. No model or score was involved. The cutoff stays at 0.7.
5. **Exact package versions.** They are pinned in `pyproject.toml` and match Kaggle's published GPU image. Every run records its versions and GPU type. Model B runs stop if either differs from an earlier model B run.
6. **One machine type.** Real runs use one Kaggle T4 GPU. Colab is only a backup. The two are never mixed within the model B runs.

### Dec 25, 2026, after the overnight work

Only smoke tests had run when these were added. No real training had started and the test set had not been scored.

7. **The report may be rebuilt after scoring.** Rebuilding reads the test labels again, because they are never saved. It works only after the one scoring, and it stops if any frozen choice or saved answer has changed.
8. **Label marks change no data.** The marks on A's 50 sampled failures are reported as a limit. If 25 or more of the 50 look wrong, the work pauses before model B is trained.
9. **If Kaggle's torch version differs from our pin,** the pin changes to match Kaggle's. Then all tests and the smoke test run again, and a new code zip is built. This is allowed only before the pilot.
10. **Final scoring runs on Anish's laptop,** and only after Anish says go.

### Dec 25, 2026, after the first pilot

No train-a or train-b run existed when this was added, and the test set had not been scored.

11. **The pilot's learning rates are extended to 2e-4 and 4e-4 for both models.** *Why:* both models did best at 1e-4, the highest rate tried, so the best rate could be higher still.

    | Tuning accuracy | 2e-5 | 5e-5 | 1e-4 |
    |---|---|---|---|
    | Model A | 0.661 | 0.784 | 0.806 |
    | Model B | 0.535 | 0.656 | 0.694 |

    Only the tuning set was used. The six finished runs are kept and four are added, so the pilot has 10 runs and the whole experiment 73. The best tuning score still wins, and ties go to the lower rate. **This is the last extension, whatever the result,** even if 4e-4 comes out best.

### Dec 26, 2026, after model A trained

No train-b run existed when this was added, and the test set had not been scored.

12. **Anish reviewed 50 of model A's failures (seed 0), and the work continues.** Claude suggested the marks and Anish reviewed them.

    | Mark | Count | Numbers in the list of 50 |
    |---|---|---|
    | Label likely wrong | 5 | 11, 24, 33, 44, 45 |
    | Unclear | 8 | 2, 10, 22, 23, 25, 31, 40, 50 |
    | Looks fine | 37 | The rest |

    That is 5 of 50, or 13 counting the unclear ones. Both are under the pause limit of 25 set in item 8. No labels were changed. The marks are reported as a limit.
13. **The training sizes stay at 336, 480, 686, 980 and 1,400.** Model A made 1,577, 1,556 and 1,621 mistakes on pool 2 for seeds 0, 1 and 2. That is enough for the largest 75% blend in every seed, so the top size doesn't drop.

### Dec 26, 2026, after model B trained, before freezing

All 73 runs had finished when this was added: 10 pilot, 3 of model A and 60 of model B. The choices had not been frozen and the test set had not been scored.

14. **We expect the verdict to be "fail."** On the tuning set, the random arm beat every blend at every size and in every seed. More failures in the mix meant lower scores.

    | Mean tuning accuracy, 3 seeds | Random | 25% failures | 50% failures | 75% failures |
    |---|---|---|---|---|
    | 336 examples | 0.523 | 0.481 | 0.423 | 0.355 |
    | 480 examples | 0.640 | 0.593 | 0.503 | 0.432 |
    | 686 examples | 0.720 | 0.683 | 0.621 | 0.508 |
    | 980 examples | 0.788 | 0.739 | 0.699 | 0.613 |
    | 1,400 examples | 0.836 | 0.802 | 0.766 | 0.671 |

    By the rules above, freezing should pick the 25% blend and a reference size of 1,400. The test set is still scored once, as planned, and the result is reported whatever it is.
15. **Anish gave the go-ahead on Dec 26, 2026** to freeze the choices and score the test set once, on the laptop (item 10).
