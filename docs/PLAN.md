# Milestone 1, task 1: carry-over test on Banking77

## Context

The product's long-term bet is that an old model's failures make the next model cheaper to train. This experiment tests that before anything else is built: **does reusing A's failures cut the training examples B needs by at least 30%?** A "no" is a valid result.

The repo holds only CLAUDE.md, the PRD, settings and .gitignore, so there is no code to reuse. The dataset counts below were measured on the real files on Dec 25, 2026. Everything labeled *estimate* was not.

## 1. Splits

| Set | Examples | Per intent | Used for |
|---|---|---|---|
| Locked test (published) | 3,080 | exactly 40 | Scored in one batch at the end |
| Tuning | 770 | exactly 10 | Learning rates, blend choice, reference size |
| Pool 1 | 770 | exactly 10 | Training A |
| Pool 2 | 7,274 | 12 to 157 | Finding A's failures; all of B's training data |
| Removed | 1,189 | | See section 2 |

The last four rows add up to the published 10,003 training examples.

- **All 77 intents are in every set.** After cleaning, the smallest intent has 32 examples: 10 + 10 + 12 left for pool 2.
- **Why pool 1 is small:** a well-trained A makes too few mistakes to study. This also means A is a modest model, which the results must say.
- Splits are made once with a fixed seed. The three experiment seeds change training and sampling, not the splits.
- B's small training samples are purely random, so they may miss a rare intent. That is what random sampling really does; we log it.

## 2. Near-duplicates

**Clean first, then split.** Otherwise copies could land on both sides of a split.

1. Normalize the text (lowercase, no punctuation, single spaces).
2. Drop training rows with identical text but different labels: **2**.
3. Drop training rows that closely match any test question: **653**. The test file is never changed, and its labels are not used here.
4. Drop training rows that closely match an earlier training row: **534**.
5. Split the remaining **8,814**.

"Closely match" means at least 0.7 overlap (Jaccard) between the sets of 3-, 4- and 5-letter chunks. In the samples I read, 0.7 caught rewordings such as "My card payment still pending" / "My card payment is still pending."

Two limits: 0.7 misses some paraphrases, and it removes a few genuinely different questions ("exchange fee" / "exchange rate"). A cutoff of 0.6 would remove far more (about 2,400) and leave one intent with only 23 examples.

## 3. Models

| | A (old) | B (newer) |
|---|---|---|
| Model | `google-bert/bert-base-uncased` | `answerdotai/ModernBERT-base` |
| First released | 2018 | December 2024 |
| Size | 110M parameters | 150M parameters |
| License | Apache 2.0 | Apache 2.0 |
| Pinned revision | `86b5e093…` | `8949b909…` |

- B is newer by release date and design, and similar in size, so this isn't just "a bigger model wins."
- Both are classifiers that output one of 77 labels. They are small enough for one free GPU.
- Banking77 questions are short (99% are 43 words or fewer), so inputs are capped at 128 tokens.

## 4. Training sizes and the failure supply

**Sizes: 336, 480, 686, 980, 1,400.** Each is about 30% smaller than the next. If random does best at 1,400, the blend must match it at 980, which is exactly 30% fewer. No curve-fitting is needed.

**Arms:** random, and blends with 25%, 50% and 75% failures. Each blend takes its random part from all of pool 2, then fills up with A's failures not already picked. For a given seed, smaller sets sit inside larger ones, and the blend's random part is also in the random arm. This removes some luck from the comparison.

**Will there be enough failures?** The largest 75% blend needs 1,050. Allowing for failures already picked at random, A must make about **1,103** mistakes on pool 2, an error rate of **15.2%**.

- Evidence: the [Banking77 paper](https://arxiv.org/abs/2003.04807) reports 83.42% for fine-tuned BERT-large with 10 examples per intent. At that 16.6% error rate, we'd get about **1,206**.
- BERT-base is smaller and our near-copies are gone, so I expect more mistakes. But the cushion is thin, so **this is likely, not proven**.

**The check:** train A three times and count failures before training any B. If any seed falls short, lower the top size for *every* arm to the largest multiple of 100 that fits, and rebuild the other sizes by the same 0.7 steps. Never repeat failures, borrow from tuning, or weaken A to get more.

## 5. Calculating the result

**Choices made on the tuning set:**
- *Blend:* the highest mean accuracy over the four sizes up to 980 and 3 seeds. Ties go to 50%.
- *Reference size:* the size where random has its highest mean accuracy. Ties go to the smaller size.

**Then, on the test set:**
- *Target* = random's mean accuracy at the reference size.
- *n\** = the smallest size where the chosen blend's mean reaches the target.
- *Saving* = 1 − n\* / reference size. If the blend never reaches it, report "not reached."

| Verdict | Rule |
|---|---|
| **Pass** | Saving is at least 30%, no group gets worse, and at n\* the blend matches or beats random at the reference size in all 3 seeds |
| **Inconclusive** | Same, but at least one seed falls short |
| **Fail** | Saving under 30%, target not reached, or a group gets worse |

**Spread:** report each seed's score, the mean, the standard deviation, the 3 per-seed differences, and a 95% range from resampling test questions. Three seeds is few: with no real difference, all 3 would still favor the blend about 1 time in 8.

**Labels are reported separately.** Random at 1,400 uses 1,400 labels. The blend needs all 7,274 pool 2 labels to find A's failures, so a pass means fewer *training examples*, not less labeling. Pool 1 (770) and tuning (770) labels are listed too.

## 6. Important groups

| Group | Intents | Test questions |
|---|---|---|
| Card safety and fraud | `lost_or_stolen_card`, `lost_or_stolen_phone`, `compromised_card`, `card_swallowed`, `pin_blocked`, `card_payment_not_recognised`, `cash_withdrawal_not_recognised`, `direct_debit_payment_not_recognised` | 320 |
| Refunds and wrong charges | `request_refund`, `Refund_not_showing_up`, `reverted_card_payment?`, `transaction_charged_twice`, `extra_charge_on_statement`, `wrong_amount_of_cash_received`, `cancel_transfer`, `top_up_reverted` | 320 |
| A's weakest | The 10 intents with A's highest pool 2 error rate, averaged over 3 seeds | 400 |
| Ordinary requests | The other 67 intents | 2,680 |

The last group checks the PRD's worry that training on failures hurts normal requests.

**"Gets worse"** means the blend at n\* is more than **3 points** below random at the reference size, averaged over seeds. With about 320 questions, 1 to 2 points can be luck; much looser would hide real harm.

All 77 intents are also reported, but don't decide the verdict: with 40 questions each, one answer moves a score by 2.5 points.

The groups, the 3-point limit and section 5's rules go in `docs/DECISIONS.md` first. The 10 weakest intents are added right after A runs.

## 7. Code, tests and smoke mode

**Files**
- `src/modelhandoff/`: `data.py`, `dedup.py`, `splits.py`, `sampler.py`, `train.py`, `scoring.py`, `run.py`
- `configs/banking77.yaml`, `notebooks/kaggle_banking77.ipynb` (thin), `docs/DECISIONS.md`, `pyproject.toml`

**Tests before any real training**
- *Data:* file hashes match; 10,003 and 3,080 rows; 77 intents.
- *Cleaning:* planted copies are caught; test file unchanged; no training row matches a test row at the cutoff.
- *Splits:* exact counts above; no overlap; every intent present; same seed gives the same split.
- *Sampler:* exact size and failure share; no repeats; only pool 2; smaller sets nested; clear error when failures run out.
- *Scoring:* hand-worked cases for accuracy, saving, "not reached", group drops and all three verdicts.
- *Test lock:* final scoring refuses to run without the frozen choices, or a second time.

**`--smoke`:** the full path on a laptop CPU with the real models: 154 training examples, a few steps, one seed, one size, random and 50% blend. It uses tuning data only, never the test set. Target: under 5 minutes after the model download. Its scores are marked as meaningless.

## 8. Runs and GPU time

| Stage | Runs |
|---|---|
| Learning-rate pilot: 3 rates × 2 models, 1 seed, tuning set only | 6 |
| Model A: 3 seeds | 3 |
| Model B: 4 arms × 5 sizes × 3 seeds | 60 |
| **Total** | **69** |

- **Settings:** 20 epochs, batch size 16, no early stopping. B's learning rate is picked on *random* data, so any tuning advantage goes to the arm we're trying to beat.
- **Time (estimate, not measured): 4 to 8 GPU hours; budget 12.** That is about 62,000 training steps at an assumed 3 to 10 per second, plus loading and saving. The pilot will replace this guess.
- Kaggle's [own guide](https://www.kaggle.com/docs/efficient-gpu-usage.md) gives about 30 GPU hours a week, so this should fit in one week.
- Weights are saved in half precision (about 19 GB in total) and split over several sessions, so the test set can be scored in one batch. Finished runs are skipped on restart.
- Failed or badly trained runs are kept and reported, never quietly rerun.

## Unclear points and disagreements in CLAUDE.md

1. **"Carve a tuning set before doing anything else."** I'd remove duplicates first. Otherwise tuning questions can have copies in the pools.
2. **"Score it once."** I read this as one batch covering A, random at all sizes and the chosen blend at all sizes, after every choice is frozen.
3. **"Random arm's best score."** Picking the best size using test scores would break the lock, so I pick it on tuning.
4. **The pass rule ignores spread.** I added "inconclusive" for results that flip between seeds.
5. **"No important group gets worse"** can't mean any drop at all, since luck alone would cause one. Hence the 3-point limit.
6. **The 30% claim depends on the largest size tested.** The result will say "up to 1,400 examples," not "in general."
7. **Label mistakes.** A [2022 paper](https://aclanthology.org/2022.insights-1.19) flagged up to 14% of Banking77's training labels as possibly wrong. A's "failures" will contain extra mislabeled examples, which may hurt the blend. I'd leave labels alone, because real logs are messy too, and report it as a limit.
8. **Same epochs** means larger sets get more training steps. I'd keep the rule, since it's simple and equal for both arms at each size.
9. **The PRD's milestone 1 also includes trying four rival tools.** CLAUDE.md doesn't, so it is not in this plan.

## Order of work

One commit per step, with tests passing and no attribution lines. Ask before any push.

1. Project setup and `docs/DECISIONS.md`
2. Data loading, cleaning and splits, with tests
3. Sampler and scoring, with tests
4. Training and `--smoke`
5. Kaggle notebook and pilot; **report real timing**
6. Train A; **report failure counts and confirm the sizes with you**
7. Train B, freeze the choices, score the test set once, write up the result

You run the Kaggle steps from your account; I prepare the notebook and read the results.

## Verification

- `pytest` passes, and the split counts match section 1 exactly.
- `--smoke` finishes on the laptop and writes a complete record to `results/`.
- Two smoke runs with the same seed pick identical examples.
- The final table can be rebuilt from the files in `results/` alone.

## Changes after approval

Added Dec 25, 2026, before any model was trained. The text above is the plan as approved. Where the two differ, this section applies.

1. **Stricter pass rule.** Two checks are added to the verdict table:
   - At n\*, the blend must also beat the random arm *at the same size*, in the mean and in all 3 seeds. A tie doesn't count as beating.
   - The blend must also reach the target at every tested size above n\*.

   If only these new checks fail, the verdict is "inconclusive." The report also gives the random arm's own saving under the same rule: the smallest size where random reaches the target, and any larger sizes that miss it. *Why:* scores wobble, so random might also match its best score with 30% fewer examples. Reuse should get credit only for what it adds.
2. **A person reads A's failures before B is trained.** After model A trains, the pipeline stops and shows 50 random failures from the first seed: text, published label and A's answer. They are for marking likely label mistakes. Nothing is removed or relabeled.
3. **No trained weights are kept.** Each run saves its tuning and test answers by question ID. Training code may load test questions but never test labels. Only final scoring loads the labels, once, after the choices are frozen. Test labels are never written to a results file; tables are rebuilt by joining IDs to the downloaded dataset.
4. **Disclosure about the 0.7 cutoff.** When the near-duplicate cutoff was chosen, sample pairs of test and training questions were viewed, with a flag showing whether their labels matched. So test questions, and a hint of their labels, influenced a data-cleaning choice. No model or score was involved. The cutoff stays at 0.7.
5. **Exact package versions.** They are pinned in `pyproject.toml` and match Kaggle's published GPU image. Every run records its versions and GPU type. Model B runs stop if either differs from an earlier model B run.
6. **One machine type.** Real runs use one Kaggle T4 GPU. Colab is only a backup. The two are never mixed within the model B runs.

**What this changes in the plan above**

- Section 8's saved weights (about 19 GB) are gone. Each run saves its answers instead.
- `src/modelhandoff/` also has `environment.py`, which checks versions and the GPU, and `backup.py`, which copies results to a private Kaggle dataset after every run.
- Between steps 6 and 7, you read the 50 failures and confirm the top size.
