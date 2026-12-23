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
