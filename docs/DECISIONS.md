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

# Milestone 2: the owned-model test (CLINC150)

Approved on Dec 26, 2026, before any LLM had answered a question and before any score was seen. Milestone 1's rules above don't apply here unless this section repeats them.

## Question

Can a small classifier trained only on an old model's recorded answers match that old model on CLINC150, within 3 points overall and 5 points in each required group?

## Data

CLINC150 has 150 intents in 10 areas. The [repo's license](https://github.com/clinc/oos-eval) is CC BY 3.0; [UCI](https://archive.ics.uci.edu/dataset/570/clinc150) lists 4.0. We credit the authors and follow the repo, pinned to commit `828f8093932c8fe6ca7936c3d2e52903b1c523de`. We use the version with 250 out-of-scope training questions, after checking that its test questions match the main version's.

| Set | Source | Questions | Used for |
|---|---|---|---|
| Locked exam | Published test | 4,500 + 1,000 out of scope | Scored once |
| Prompt set | Published validation | 450 + 50 out of scope | Timing, choosing the old model and prompt |
| Rehearsal set | Published validation | 750 + 49 out of scope | New model's settings, practice exam |
| Spare | Published validation | 1,589 | Writing label descriptions |
| Recorded traffic | Published training | 7,250 + 250 out of scope | Old model answers, new model learns |
| Later | Published training | 5,706 | Recorded only if the planned improvement is triggered |

- **Out-of-scope questions are included,** with `out_of_scope` as a 151st answer. Real users ask things outside the menu.
- **Cleaning compares text only,** with milestone 1's method and 0.7 cutoff. First remove tuning and training questions that match the exam, then training questions that match tuning, and repeats within each. The exam never changes.
- **Removed:** from tuning, 100 that match the exam and 112 repeats. From training, 579 that match the exam, 280 that match tuning and 1,185 repeats. One of the 100 was out of scope, so the rehearsal set has 49 of those instead of 50.
- **Only the cleaning code reads the exam's text,** and it never reads the exam's labels. No model sees an exam question until everything is frozen.
- **True labels of training questions are dropped as the file is read.** The new model learns only from recorded answers. Its settings are picked by agreement with the old model on the rehearsal set.

## Old model

One of three open models, each a 4-bit version under Apache 2.0:

| Model | Fingerprint |
|---|---|
| `qwen3.5:4b-q4_K_M` | `d8b0f5e9760c…` |
| `gemma4:e4b-it-q4_K_M` | `dc35e8d9c606…` |
| `qwen3.5:9b-q4_K_M` | `56671c2ab938…` |

- **Everything the old model does runs on one Kaggle T4,** through Ollama v0.40.26. No LLM is downloaded or run on the laptop. No Ollama cloud, API key or paid service is used.
- **Any difference stops the run:** Ollama's version, a model's fingerprint, the GPU type, or a model that isn't fully on the GPU. Full fingerprints are in `configs/clinc150.yaml`.
- **Settings:** temperature 0, seed 0, thinking off, one question at a time.
- **Timing test:** 5 warm-up questions, then at least 10 minutes of nonstop questions per model, cycling through the prompt set with the longest prompt. Compare the median time in the first and last 2 minutes and use the slower one. A model over 2.5 seconds is dropped. If all three are dropped, stop.
- **Prompts:** three, written before any score. They are in `configs/clinc150_prompts.yaml`: labels only, labels with short descriptions, and labels grouped by area.
- **Choice:** every remaining model answers the prompt set with every prompt.
  1. A prompt with over 5% invalid answers is out.
  2. Each model keeps its most accurate prompt, counting all 500 questions. Ties go to the shorter prompt.
  3. That pair must also reach 75% on the 450 in-scope questions. If no pair does, stop.
  4. The highest accuracy wins. If other models are within 2 points of it, the fastest of them wins.
- **Repeat check:** the chosen pair answers 100 of its questions again, and the number of changed answers is reported.
- **Proof that the GPU is used:** Ollama must report the whole model on the GPU, the GPU itself must show the memory in use, and any layer count in Ollama's log must be complete. Ollama's own figure isn't enough, because it reports a full GPU when it can't read its log. This is checked after loading and before every batch is saved.
- **Saving:** answers go to a private Kaggle dataset in batches of 250, so a stopped session loses at most one batch. This dataset is separate from milestone 1's, because each save replaces the whole file. Model files are never in it or in git.

### The choice, frozen on Dec 26, 2026

`compare` ran on Kaggle, and the rule above picked **`gemma4:e4b-it-q4_K_M` with the descriptions prompt**.

| On the prompt set | |
|---|---|
| All 500 questions | 92.6% |
| In scope (450) | 94.0% |
| Out of scope (50) | 80.0% |
| Invalid answers | 0 |
| Time per question | 0.12 seconds |
| Changed when 100 questions were asked again | 1 |

These figures are copied from that run. The full tables, including the two models that lost, are in the private results dataset (`choice.json`, `comparison.md` and `answers/`).

- **Frozen:** the model and its fingerprint, the prompt's exact text, the options and Ollama 0.40.26. They are listed under `frozen` in `configs/clinc150.yaml`.
- **Every later stage reads the choice from `choice.json`** and stops if it differs from the frozen one, or if the saved answers behind it were made with another setup. The GPU type and platform must also match those answers.
- **Answers aren't perfectly repeatable,** as the 1 change in 100 shows. Every question is answered once, and that saved answer is the one that counts.

**Invalid answers.** Only capitals, spaces, quote marks and end punctuation are fixed. Anything that still isn't one of the 151 labels is invalid. There are no retries and no guessing. Invalid answers are left out of training, with the count reported. In the prompt scores and the exam they count as wrong.

## New model

- **Pilot:** BERT-base and ModernBERT-base, each at 5e-5, 1e-4 and 2e-4, for 10 epochs. The best agreement with the old model on the rehearsal set wins. There is no extension.
- **Official model:** seed 0, named now. Seeds 1 and 2 are scored in the same batch to show the spread.
- **Smaller sizes:** 1,875 recorded answers with one seed and 3,750 with three, judged only on the rehearsal set.
- **One planned improvement:** if mean agreement over 3 seeds rises by at least 1 point from 3,750 to 7,500 answers, record all remaining training questions and retrain the three official seeds and the bad model once. The retrained model becomes the official one, even if its rehearsal score is lower. Nothing else changes after the rehearsal.

### Details fixed before any training

Added on Dec 26, 2026, before the old model had answered a recorded or rehearsal question and before any training.

- **Agreement** is the share of the 799 rehearsal questions where the new model gives the old model's answer. An invalid old answer counts as a disagreement. Training code gets the rehearsal questions without their labels, so it can't use anything else.
- **Pilot:** seed 0 and all 7,500 recorded answers. Ties go to BERT-base, which is smaller, then to the lower learning rate.
- **Sizes** count recorded questions, in the saved random order, so each smaller set sits inside the larger one. Invalid answers are dropped after that.
- **The planned improvement** compares 3-seed means at 3,750 and 7,500, using exact counts instead of rounded figures.
- **The official seed 0 repeats the pilot's winning setup** in a fresh run. The report counts how many rehearsal answers changed, which shows how repeatable training is.
- **14 runs:** 6 pilot, 4 smaller, 3 official and 1 bad. The improvement adds 4 more.
- **Every run must match the others** in machine, package versions, training code and settings. A crashed run is kept on record and may be tried again. A finished run is never repeated.

### Saved models

Decided on Dec 26, 2026, before any training. It replaces milestone 1's rule that no weights are kept. That rule was there to keep weights out of git, and they still never go into git.

- **What is saved:** the 3 official seeds and the bad model, plus their retrained versions if the improvement is due. Pilot and smaller-size models are not saved.
- **Where:** one private Kaggle dataset per model, named `modelhandoff-clinc150-<run>`, because an upload replaces a dataset's contents. Weights never go into the results dataset, and the backup code refuses them.
- **What each one holds:** the weights in full precision, the tokenizer, and `details.json` with the label order, settings, code version and machine.
- **A run is finished only after its model is proven safe.** In this order: upload, download again, compare every file's hash, load the downloaded copy, and check that it gives exactly the same answer to every rehearsal question. Only then is the run record written, with the dataset's name, version and file hashes. Any different answer stops the stage.
- **After a cut-off** before that point, the run counts as unfinished. It is trained and uploaded again as a new version. The run record always names the version that was checked.
- **The exam stage must load these saved models and never retrain.** It must check the hashes first. The rehearsal checks them too, and lists the models the exam will use.

**The `all` stage** runs record and train, then record and train again only if the improvement is due, then rehearse, then stops. It can't open the exam. After a cut-off, running it again skips every saved answer and finished run.

### Rehearsal

It runs once training is complete, and it is the first time rehearsal labels are used for the new model. It reports:

- a practice exam for the official model, the other two seeds and the bad model, with both scorers
- the disagreement rate, overall, in scope and out of scope
- the expected chance of a pass, overall and for each required group

**How the chance is worked out.** Draw a pretend exam from the rehearsal questions: 4,500 in scope and 1,000 out of scope, which are the exam's published sizes. Apply the verdict rules, repeat 10,000 times with a fixed seed, and count the passes. This gives two figures. One takes the rehearsal rates as exact. The other first redraws the rehearsal itself, to allow for it being small, and **this is the one to trust**. Questions are drawn separately in and out of scope, because the rehearsal is 6% out of scope and the exam is 18%.

**Its limits.** Only 49 rehearsal questions are out of scope, so that group's chance is rough. A kind of mistake that never shows up in the rehearsal counts as impossible. The settings were also picked on these questions, which flatters the new model slightly. The chance changes no rule.

## Required groups

- **Money and cards:** the 30 banking and credit card intents.
- **Out of scope:** `out_of_scope`.

A question belongs to a group if either model's answer does. True labels would break the disagreement shortcut, because every label would be needed to know the groups. This rule still includes every question in the group that only one model got right. The other 8 areas and a small fraud group are reported but decide nothing.

## Verdict

The gap is the new model's accuracy minus the old model's on the same questions. Its paired 95% range adds one to each disagreement count, so it still works when there are few (Bonett and Price, 2012).

For the whole exam the margin is 3 points. For each required group it is 5 points, because at 900 to 1,000 questions a 3-point limit would reject equally good models too often. A range entirely above minus the margin passes. A range entirely below it fails. Anything else is "not enough data."

| Result | Rule | AWS |
|---|---|---|
| Full pass | Overall and both groups pass | Can start |
| Overall pass, group unproven | Overall passes, no group fails, at least one is "not enough data" | Can start, but that group stays on the old model |
| Not enough data | Overall is "not enough data" and nothing fails | Blocked |
| Fail | Overall or any required group fails | Blocked |

"Overall pass, group unproven" is never called a full pass, and the report names the group. For an unproven group, the report also gives the share of the old model's answers in it that a router would miss, because a router sees only the new model's answer.

**The bad model** is the official setup with every recorded answer for these 10 intents removed: `report_fraud`, `report_lost_card`, `freeze_account`, `account_blocked`, `transfer`, `pay_bill`, `card_declined`, `pin_change`, `damaged_card` and `credit_limit_change`. If it doesn't fail, the exam is broken and AWS stays blocked.

**Checking only disagreements** must give the same gaps, ranges and verdict as checking every true label. The arithmetic guarantees this, so a mismatch means a bug. What we learn is how many labels it saves. 50 random agreements are also checked for shared mistakes.

**Speed and cost.** Both models are timed on the same GPU type, one question at a time, for at least 10 minutes. The report names the hardware and gives the median, the slowest 5% and computing seconds per 1,000 requests. An example dollar cost uses one published hourly price for both and is labeled as calculated.

## Limits to state with any result

- The old model is an open LLM standing in for a rented one. It may have seen CLINC150 during its own training.
- Out-of-scope questions are about 3% of recorded traffic but 18% of the exam. If the remaining 5,706 training questions are recorded, the share falls to about 2%, because every out-of-scope question is already in the first batch.
- A required group can be up to 5 points worse and still pass.
- Training questions are spread evenly across intents, unlike real traffic.
- This is one dataset and one old model.
