# Deviations from the evaluation plan

[EVAL_PLAN.md](EVAL_PLAN.md) has not been edited since the first validation run. Everything that differs from it is listed here with its date, reason and numbers. The plan is commit `74774c9`.

## 1. The gate rule failed and was overridden (24 December 2026)

**Rule.** "Before generation, A and E are run on the validation set. If E is not at least 5 points ahead, stop and rethink the question."

**Result.** On the 200 validation problems the reference is not ahead. The run used plan commit `74774c9`, and the result files are kept with the other run outputs outside this repository (`gate/base/results.json` and `gate/reference/results.json`).

| Condition | Passed | pass@1 | 95% Wilson interval |
| --- | --- | --- | --- |
| A, base | 145 of 200 | 72.5% | 65.9 to 78.2 |
| B, base with the repair loop | 154 of 200 | 77.0% | 70.7 to 82.3 |
| B0, base with retries without feedback | 150 of 200 | 75.0% | 68.6 to 80.5 |
| E, reference | 138 of 200 | 69.0% | 62.3 to 75.0 |
| F, reference with the repair loop | 140 of 200 | 70.0% | 63.3 to 75.9 |

E minus A is -3.5 points, 95% interval -9.5 to +3.0, McNemar p 0.35. The rule asks for +5. Work stopped there, before any generation or training.

**Decision.** The project owner overrode the rule and changed the question. It was: how much of the gap to a code model of similar size can be closed? It is now: **does fine-tuning the base model on its own execution-verified answers improve it, and how much does the repair loop add?**

**What stays the same.** The headline comparison is still the fine-tune against the base (C against A) on the primary test set, with the same rules for win, tie and loss. All other comparisons, stop rules and measures are unchanged. No test problem and no invented problem had been run by any model when this was decided.

**The reference** stays in the evaluation as a yardstick only. It is not replaced, and no other reference is added.

## 2. Problems with asserts that pass or fail by chance were removed (24 December 2026)

**Reason.** A repeated run of the stored solutions gave another verdict for a few pool problems. An assert that depends on chance cannot verify an answer.

**Rule**, the same for every problem and written before the results were known, except for the last sentence. The stored solution runs five times in new processes, each with its own hash seed, random state and addresses, and once at each of three other dates if the program could read the clock. A problem is flagged if the outcome of any assert differs between these runs, or if the asserts themselves use the clock, random values, the order of a set, `id` or `hash`. How a model did on a problem plays no role. Two pool problems failed all five runs although they had passed when the pool was built. One depends on the order of a set and one on random names, so a verdict that changed since then was added to the rule. The code is `src/honellm/flaky.py`.

**Result.**

| Set | Checked | Flagged | Left |
| --- | --- | --- | --- |
| Training pool | 8,496 | 58 | 8,438 |
| Validation | 200 | 0 | 200 |
| Primary test set, only its own solutions | 541 | 0 | 541 |
| Invented, only their own solutions | 60 | 0 | 60 |

The plan's "all 8,496" problems of the training pool are therefore 8,438. The limits of 6,000 and 3,000 examples do not change.

**Validation numbers before and after.** They were computed again from the saved answers. Nothing was flagged in the validation set, so they are the same.

| Condition | Before | After |
| --- | --- | --- |
| A, base | 145 of 200, 72.5% (65.9 to 78.2) | the same |
| B, base with the repair loop | 154 of 200, 77.0% (70.7 to 82.3) | the same |
| B0, base with retries without feedback | 150 of 200, 75.0% (68.6 to 80.5) | the same |
| E, reference | 138 of 200, 69.0% (62.3 to 75.0) | the same |
| F, reference with the repair loop | 140 of 200, 70.0% (63.3 to 75.9) | the same |

| Comparison | Points before (95% interval) | McNemar p | After |
| --- | --- | --- | --- |
| E minus A, the gate | -3.5 (-9.5 to +3.0) | 0.35 | the same |
| B minus A | +4.5 (+2.0 to +7.5) | 0.004 | the same |
| B0 minus A | +2.5 (+0.5 to +5.0) | 0.06 | the same |
| B minus B0 | +2.0 (-1.0 to +5.0) | 0.34 | the same |
| F minus E | +1.0 (0.0 to +2.5) | 0.50 | the same |
| F minus B | -7.0 (-13.0 to -1.0) | 0.04 | the same |

**Limit.** Five runs miss asserts that fail only rarely.

## 3. The stop rule for bad tests fired and was overridden (24 December 2026)

**This is an override of a stop rule, decided by the project owner.**

**Rule.** "50 verified answers are read by hand. If more than 10% are wrong for their problem, fix the filter first."

**First reading.** 11 of 50 answers (22%, 95% interval 12.8 to 35.2) were wrong for their problem although they pass all its asserts. The rule fired, and work stopped before training.

**Remedy.** The plan's own remedy was used once: the filter was made stricter. Every answer runs next to the dataset's own solution on the inputs of the asserts and on up to 100 changed ones, and is dropped if it returns, raises or prints something else. The dataset's solution only judges, its text is not used for training. The rule was committed (`d409fc3`) before any answer was run through it and was not changed afterwards. It is described in `src/honellm/differential.py`.

**Calibration** on the first 50: the filter drops 5 of the 6 wrong answers whose mistake the dataset's solution does not share, and 4 of the other 44. These 6 were known when the rule was written, so this is not a blind test.

| Training examples | All | From problems not always solved |
| --- | --- | --- |
| Before | 5,945 | 2,808 |
| Dropped by the stricter filter | 1,329 | 876 |
| Failed when they were run again | 6 | 6 |
| **Left** | **4,610** | **1,926** |

The overlap checks were repeated on what is left and flagged nothing. The minimums of 3,000 and 1,000 examples hold. **430 of the 4,610 examples were kept without a comparison with the dataset's solution**, almost all because they use random values, files, the clock or something else besides their arguments.

**Second reading.** 50 new answers, and 20 more from problems that are not always solved, drawn with fixed seeds. By the plan's wording:

| Wrong for the problem | Count | Share | 95% Wilson interval |
| --- | --- | --- | --- |
| 50 before the stricter filter | 11 of 50 | 22% | 12.8 to 35.2 |
| **50 new ones after it** | **6 of 50** | **12%** | **5.6 to 23.8** |
| 20 new ones, not always solved problems only | 3 of 20 | 15% | 5.2 to 36.0 |

This is still over the limit of 10%. A narrower count leaves out answers whose mistake the dataset's solution shares. It gives 6 of 50 before and 4 of 50 (8%, 3.2 to 18.8) after the filter, but it is not the plan's definition and does not decide anything here.

**Decision.** The project owner decided to continue anyway, to train on the 4,610 examples as they are, and to accept the estimated share of wrong answers as a limitation. The filter will not be made stricter again. No model had been trained when this was decided.

## 4. One verdict differed between the two machines, and the recorded verdicts were kept (24 December 2026)

**What was missing.** The test answers were scored on one Linux machine and then all run again on a Mac with `sandbox-exec`. The plan has no rule for a verdict that differs between the two.

**Result.** One of 3,041 checks disagreed. For MBPP/392, conditions B and D end on the same slow program. For B it was cut off at the 60 second limit, on the scoring machine and on the Mac. For D it finished in 45.7 seconds on the scoring machine and was cut off on the Mac.

**Decision, made by the project owner:** the recorded verdicts are kept, so B fails and D passes this problem. The plan scores on one Linux machine, counts timeouts as fails and forbids reruns because of a result. The cost is that D keeps one pass that B missed only by timing. The test results were known when this was decided.

| Option | B passed | D passed | B minus A, points (95% interval) | D minus C, points (95% interval) |
| --- | --- | --- | --- | --- |
| **As recorded (kept)** | 303 of 541 | 306 of 541 | +2.2 (+1.1 to +3.5) | +2.6 (+1.3 to +4.1) |
| Both fail | 303 of 541 | 305 of 541 | +2.2 (+1.1 to +3.5) | +2.4 (+1.1 to +3.7) |
| Both pass | 304 of 541 | 306 of 541 | +2.4 (+1.3 to +3.7) | +2.6 (+1.3 to +4.1) |

No win, tie or loss changes under any option. C against A, the headline, is not affected at all.

## 5. The app serves the uncompressed file, not a quantized one (25 December 2026)

**What happened.** The plan does not cover the file format the app runs. The first quantized file, Q4_K_M, was checked on the 200 validation problems before the app was built. It passed 134, the full precision model 146: a difference of -6.0 points (95% interval -12.0 to 0.0). That missed the threshold set before the run: at most 3 problems fewer, and the lower end of the interval above -6 points. This result stays on record in `results/quantized_validation.json`.

**What was ruled out.** The prompts are the same token for token on all 200 problems. The merged model at full precision gives the same 200 answers as the base model with the adapter. A Q4_K_M file made again from that merge is identical to the first one, byte for byte.

**Probe.** 40 validation problems were drawn with a fixed seed and committed (`9dfb930`) before any of these runs. Greedy first answers, on a laptop processor:

| File | Size | Passed | Same code as full precision | Same verdict | Tokens per second | Highest memory |
| --- | --- | --- | --- | --- | --- | --- |
| Full precision | | 33 of 40 | | | | |
| Q4_K_M | 1.11 GB | 29 of 40 | 11 of 40 | 32 of 40 | 14.9 | 2,300 MB |
| Q5_K_M | 1.26 GB | 27 of 40 | 17 of 40 | 32 of 40 | 12.9 | 1,802 MB |
| Q8_0 | 1.83 GB | 30 of 40 | 32 of 40 | 37 of 40 | 9.7 | 2,353 MB |
| f16 | 3.45 GB | 32 of 40 | 39 of 40 | 39 of 40 | 5.7 | 3,887 MB |

The f16 file runs in the same program with the same prompts and stays close to full precision, so the drop comes from the compression.

**Choice.** The rule was fixed before the probe: take the smallest file whose share of same code is within 10 points of the f16 file, run it on all 200 and apply the same threshold. Only f16 qualified. It passed 144 of 200, a difference of -1.0 points (95% interval -2.5 to 0.0), with the same code on 195 and the same verdict on 198. **The app serves the f16 file.** The cost is speed: 5.6 tokens per second, a median of 18.5 seconds per answer and 95 seconds for the slowest.

Q8_0 missed the rule by 3 answers and was not run on all 200, so nothing is claimed about it there. No test problem was used. All numbers are in `results/quantized_files.json`.

## Corrections to the entries above

The entries themselves are left as they were written.

**25 December 2026, gate interval.** Entries 1 and 2 give the 95% interval of E minus A on validation as -9.5 to +3.0. The saved result file, `results/validation/E_vs_A.json`, says -10.0 to +2.5. The saved file counts. The difference is still -3.5 points, and the verdict is unchanged: the gate failed.

**25 December 2026, "by hand".** Where the plan's rule in entry 3 says "by hand", the 50 answers were read one by one in the work sessions, not by me.
