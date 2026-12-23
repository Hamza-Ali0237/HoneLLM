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
