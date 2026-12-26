# Overnight report, Dec 25, 2026

## Where things stand

All five steps are done and committed on the local `banking77` branch. Nothing was pushed, and `main` is unchanged.

- **Real training:** none. Only smoke tests ran, on the laptop.
- **Locked test set:** not scored. No real run exists.
- **Kaggle:** nothing was uploaded or run. The notebook has never run on Kaggle, so its first stage, `check`, is a real test of it.

**Your next step:** answer the questions below, then start at "Your Kaggle steps."

## Decisions I need from you

1. **Is it OK to rebuild the report after scoring?** You asked for labels to be loaded once. `score-test` runs once and then refuses. But `report` has to read the labels again to rebuild the tables, because they are never saved. It only works after scoring, and it stops if any choice or answer has changed, so it can't give a different result. *My suggestion: keep it.*
2. **What happens after you mark label mistakes?** I assumed your marks change nothing in the experiment and are only reported as a limit. If many of the 50 look wrong, decide before training B whether to go on. Changing the rules after seeing B's scores would weaken the result.
3. **If Kaggle's torch isn't 2.11.0, which way do we go?** The notebook stops rather than replacing torch, because torch must match the GPU driver. *My suggestion: change our pin to Kaggle's version, rerun the tests and smoke test here, and make a new zip. This is safe only before model B's pilot.*
4. **Who runs the final scoring?** `freeze` and `score-test` need no GPU, so they can run on this laptop. I won't run either without your go-ahead.

One thing to know: the stricter pass rule makes "inconclusive" more likely. The blend must now beat random at the same size in all 3 seeds, and a tie doesn't count.

## What I did

| Step | Result | Commit |
|---|---|---|
| 1. Your changes A1 to A6 | Done, and recorded in `DECISIONS.md` and `PLAN.md` | `cf5536f` |
| 2. Smoke test twice | Identical examples both times | no code change |
| 3. Review | 7 problems fixed, each with a test | `d8ca264` |
| 4. Notebook and zip script | Drafted and tested without Kaggle | `fb58f68` |
| 5. This report | | the commit that adds this file |

### Look-alike check on every kept row

```
kept rows checked 8814 test questions 3080 pairs 27147120
rows at or above 0.7: 0 | highest overlap found: 0.699552 | seconds 41
```

This compared every pair directly, without the shortcut the cleaning code uses.

### Review of train.py and run.py

**Test-label leaks: none found.** Test questions are loaded as a type with no label field. The label loader refuses to open before the choices are frozen. A test confirms that no earlier stage opens it.

**Fixed problems**

| Problem | Fix |
|---|---|
| Results never left Kaggle, so a disconnect could lose everything | Back up after every run, and stop if the backup fails |
| A finished run was reused even if its settings or examples had changed | Compare them first, and stop on any difference |
| B's runs could differ in training code or settings, not just machine | All of these must match across B's runs |
| Results merged from two machines would pass the freeze | The freeze checks them too |
| `prepare` could overwrite the splits after runs existed | It refuses if the new splits differ |
| Kaggle's copy has no git, so the code version was "unknown" | The zip carries the commit number |
| An unlisted seed gave an unclear error | It is refused with a clear message |

**Arms:** apart from the examples they are given, all arms get the same starting weights, number of steps, order of shuffling, learning rate and settings. Half precision on a GPU can skip a few optimizer steps. That can differ between runs, so each run now records how many were skipped.

## Test output

```
part-a.log: 13 passed in 15.26s
part-b.log: 82 passed in 8.94s
part-run1.log: 8 passed in 27.27s
part-run2.log: 8 passed in 20.10s
part-run3.log: 7 passed in 23.57s
part-run4.log: 7 passed in 20.57s
tests collected: 125 | passed: 125 | all parts passed: yes | 31s
```

To run them yourself: `.venv/bin/pytest`. In one process it takes about two minutes.

## Smoke test output

This is from the final code. The two runs overlapped, so each took a little longer than it would alone (22 to 28 seconds earlier in the night).

| | Run 1 | Run 2 |
|---|---|---|
| Total time | 33.4 s | 30.7 s |
| Model A, 154 examples | 7.3 s | 7.6 s |
| Model B random, 96 examples | 12.5 s | 9.8 s |
| Model B 50% blend, 96 examples | 8.5 s | 7.7 s |

```
splits identical: True
A's failures identical: True | review sample identical: True
a-s0: training ids identical and in the same order: True (154) | answers identical: True
b-blend50-n96-s0: training ids identical and in the same order: True (96) | answers identical: True
b-random-n96-s0: training ids identical and in the same order: True (96) | answers identical: True
```

The smoke report says "Verdict: fail" with about 1% accuracy. **That means nothing.** Each model trained for 6 steps, and the smoke test uses tuning questions in place of the test set. It shows that the stages connect, not that the models learn. The pilot is the first check of that.

## Your three Kaggle questions

**1. How does the code get there?** As a zip you upload as a private Kaggle dataset. `python -m modelhandoff.package` builds it from the latest commit. It holds only code and settings, and stops if anything looks like a secret. No GitHub access is involved.

**2. How are finished runs saved?** After every run, all results go to a second private Kaggle dataset as one file. If that fails six times, the run stops. The next session restores the file and skips finished runs. A test kills a session in the middle of B's 6th run and resumes on a "new machine": only that run is repeated.

**3. Do the pinned versions work on Kaggle?** Probably, but only Kaggle can confirm it.
- The pins match what Kaggle's [public release notes](https://github.com/Kaggle/docker-python/releases) list for its GPU image, v171 to v174 (November 17): torch 2.11.0, transformers 5.20.2 and numpy 2.1.3. I found no notes on PyYAML's version there; the notebook installs ours if it differs.
- That image uses Python 3.13, and so does this laptop's environment now.
- A newer image may be live. Before any real run, the `check` stage compares every version, requires exactly one visible T4, tests the backup, and runs the smoke test on the GPU in half precision.

## Problems and risks

- **Backups from inside a notebook are unproven.** Kaggle's docs say its library is signed in automatically there, but I couldn't confirm that this includes uploading. An [older report](https://github.com/Kaggle/kagglehub/issues/181) describes the first upload working and the second being refused. So `check` creates, reads and updates the backup before any training. Step 5 below has a fallback.
- **Kaggle updates its image from time to time.** If that happens partway through model B, the remaining runs will stop on purpose. Pinning the notebook's environment should prevent it.
- **GPU time is still a guess:** 4 to 8 hours from the plan, plus backup time after each run. The pilot gives real numbers.
- **A may make too few mistakes.** It needs roughly 1,103 per seed for the full sizes. If it falls short, the sizes shrink automatically and `train-a` prints the new ones.
- **My mistakes tonight:** one commit made duplicate matching slower (57 s, up from 31 s). The next commit fixed it, and it now takes 3 s with the same results. Also, before you asked for made-up labels, my tests read the real test labels to check counts and score fake answers. No model was involved, and the current tests don't read them.

## Your Kaggle steps

Button names may differ slightly from what you see.

**Set up once**

1. Check that your Kaggle account is phone-verified. Kaggle asks for this before allowing GPUs and internet access.
2. Create a new dataset, upload `dist/modelhandoff-code.zip`, name it `modelhandoff-code`, and keep it **private**.
3. Create a new notebook and import `notebooks/kaggle_banking77.ipynb`. Keep it private.
4. In the notebook's side panel:
   - Add your `modelhandoff-code` dataset as an input.
   - Set the accelerator to **GPU T4 x2**. The code uses only one.
   - Turn internet **on**.
   - Pin the environment, so it doesn't change between sessions.

**Run the stages, one at a time**

For each stage, edit the settings cell, then use **Save Version → Save & Run All**. It keeps going after you close the browser. **Never run two versions at once.** They would overwrite each other's backup.

5. **`check`:** put your Kaggle username in `BACKUP` and leave `STAGE = "check"`.
   - Good signs in the log: "The backup can be read and updated", "This machine can do real runs" and "Smoke test finished".
   - If the backup fails: create an API token in your Kaggle settings, add it under **Add-ons → Secrets** as `KAGGLE_API_TOKEN`, and run `check` again. Never paste the token into a cell.
   - If it says torch differs, stop and send me the log.
6. **`pilot`:** set `STAGE = "pilot"`. Send me the log so I can work out the real time needed. If the best tuning accuracy for either model is very low, such as under 50%, stop, because something is wrong.
7. **`train-a`:** set `STAGE = "train-a"`. It prints the failure counts, the training sizes and 50 failures. Read them, note likely label mistakes, and send me the log.
8. **`train-b`:** set `STAGE = "train-b"` and `TOP_SIZE` to the largest size that `train-a` printed. If the session ends early, run the same version again. It continues where it stopped.

**Bring the results home**

9. Open your private `modelhandoff-results` dataset and download `results.bundle`. Then run:

   ```
   cd ~/Projects/ModelHandoff
   .venv/bin/python -m modelhandoff.backup unpack banking77 ~/Downloads/results.bundle
   ```

10. Stop there and tell me. Freezing the choices and scoring the test set come next, and scoring happens only once.
