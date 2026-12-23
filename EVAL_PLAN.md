# Evaluation plan

Written and committed before any model was run on anything. Every results file records the commit of the last change to this file, `prompts/` or `data/`.

## Question

Qwen3-1.7B is a small general model. Qwen2.5-Coder-1.5B-Instruct is a code model of similar size. How much of the gap between them does a LoRA fine-tune close, when it is trained only on the general model's own answers that passed real tests? And how much does a repair loop add, which shows the model what failed and lets it try again?

A tie or a loss is a valid outcome and is published the same way as a win.

## Conditions

| | Model | Repair loop |
| --- | --- | --- |
| A | base | no |
| B | base | up to 3 repairs |
| C | fine-tune | no |
| D | fine-tune | up to 3 repairs |
| E | reference | no |
| F | reference | up to 3 repairs |

- Base: `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Fine-tune: the base with one LoRA adapter, trained as described below.
- Reference: `Qwen/Qwen2.5-Coder-1.5B-Instruct` at revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`. It is a yardstick. It was pretrained on far more code, so D against E is not a like-for-like comparison, and any text that shows both says so.

Two control runs, B0 and D0, are secondary: the base and the fine-tune get up to 3 new samples of the same prompt, without being told what failed. They show whether the loop helps because the model reads the failure or only because it gets more tries.

## Problems

| Set | Problems | Used for |
| --- | --- | --- |
| HumanEval+ and MBPP+, pooled | 163 + 378 = 541 | the primary result |
| Validation, held out of the training source | 200 | every choice made along the way |
| Invented for this project | 60 | secondary, reported separately |

The files and their checksums are in `data/manifest.json` and `data/invented.sha256.json`. The invented set was audited and frozen on 24 December 2026, before any model saw it. It is not edited again without an entry in the change log or, later, in `DEVIATIONS.md`.

### Which examples are visible

The model and the repair loop see the visible examples and nothing else. The hidden tests are used once, on the final answer.

- **HumanEval+**: every place in the docstring of the asked function where `name(...)` is followed by a separator (`==`, `=`, `=>`, `==>`, `->`, `➞`, "returns", "should return", or the line break after a `>>>` line) and then a Python literal. The parser is `examples` in `src/honellm/problems.py`. An example that the benchmark's own solution does not satisfy is dropped. This gives visible examples for 137 of 163 problems.
- **MBPP+**: the asserts that MBPP itself lists for the task, 3 to 7 per problem. All 378 have them.
- **Validation**: the first 3 asserts. **Invented**: the 3 written into the problem.
- A problem without visible examples gets no repair and counts with its first answer in B, D and F.

The full tests include the visible ones, as in the published benchmarks.

### Known faults in the benchmarks

One rule for all of them, applied to every model alike and before any model saw a test problem:

1. The benchmark's own solution is run against the benchmark's own tests, in the sandbox on Linux. If it passes, the problem stays exactly as published.
2. If it fails because of the test script, the script may be corrected, but only so that it does what it is plainly meant to do. Prompts, inputs and expected values are never touched. The correction counts only if the benchmark's own solution then passes every input and a wrong answer still fails.
3. If that is not possible, the problem is excluded for all conditions.
4. The time limit for the full tests is 60 seconds, or 240 seconds for a problem whose own solution needs more than 10 on Linux.

| Problem | Finding | Result |
| --- | --- | --- |
| HumanEval/32 | the script swaps two arguments, and with that corrected the benchmark's own solution still misses 2 inputs that have a root | excluded |
| MBPP/590 | the script allows a small float tolerance but does not apply it inside a nested tuple, and the last digit differs between machines | corrected: the parts of the tuple are compared one by one with the script's own tolerance |
| MBPP/599, HumanEval/139 | pass, in 34 and 12 seconds | 240 second limit |

The other 538 pass unchanged. The check is repeated on the scoring machine before the first test run (`python -m honellm.references`). A problem that fails there is listed in the results and still counts, for every condition.

MBPP/737, MBPP/787 and MBPP/794 accept an answer that always returns `None`. They stay in too.

## Decoding

- Greedy decoding (temperature 0), repetition penalty 1.0 for every model, also when sampling. The reference model's own default of 1.1 is not used.
- Thinking mode off for the base and the fine-tune (`enable_thinking=False`).
- At most 768 new tokens. Generation stops at the model's end-of-turn tokens and has no other stop rule. The share of answers that reach the limit is reported.
- Each model's own chat template, one user message, no system message from us.
- Weights in float16, one engine and one version for all conditions.
- The prompts are `prompts/solve.txt` and `prompts/repair.txt`, the same for every model. `solve_message` in `src/honellm/prompts.py` adds the visible examples below the task, except for HumanEval+, where they are already in the docstring.
- The code is the first Python block of the answer. If the block is never closed, everything after its start counts. Without any block, the whole answer counts. The imports and helper functions that a prompt already contains are put in front of the answer.
- Controls B0 and D0 sample at temperature 0.7, top-p 0.8, top-k 20 with seed 13.

## Repair loop

1. The first answer is the greedy one, so B starts from the answers of A, D from C and F from E.
2. The code runs on the visible examples. If all pass, the loop stops.
3. Otherwise the model sees the task, its latest code and the feedback, and answers again. Earlier attempts are not shown. This happens at most 3 times, so there are at most 4 answers.
4. The final answer is the first one that passes all visible examples. If none does, it is the one that passes the most, and the earliest of those.

Feedback, built by `feedback` in `prompts.py`: at most 3 failed examples, each with the assert, and what the function returned, or the error, or that it ran out of time. Each quoted part is cut at 300 characters and the whole at 1,200. If the code fails before any example runs, only that error is shown.

## Running the answers

In the sandbox described in [docs/SANDBOX.md](docs/SANDBOX.md), on Linux, one machine for all conditions. Limits: 10 seconds for the visible examples, 60 seconds for the full tests (240 for the two slow problems above), 4 GB of memory, with numpy available because the published test scripts need it. A pass means that every test passed and the run reached its end. Everything else is a fail, including timeouts and answers without code.

## Measures

- **Primary: pass@1**, the share of problems whose final answer passes all tests. Always given as a count, a total, a percentage and a 95% Wilson interval.
- **Paired comparisons**: the difference in points, a 95% bootstrap interval (10,000 resamples of problems, drawn within each benchmark, seed 13) and an exact McNemar p-value.

The code is `src/honellm/metrics.py`.

## Primary comparisons

On the 541 pooled problems:

1. **C against A**: does the fine-tune help? This is the headline.
2. **B against A**: does the loop help the base?
3. **D against C**: does the loop help the fine-tune?

The McNemar p-values of these three are reported with Holm's correction. The verdict comes from the interval and the rule below, not from the p-value.

Everything else is secondary and gets no verdict in the headline: F against E, D against B, C and D against E, D against D0, B against B0, HumanEval+ and MBPP+ separately, the invented set, passes by attempt, tokens and seconds per problem.

## Decision rules

For each primary comparison:

- **Win**: at least 3 points higher, and the whole 95% interval above 0.
- **Loss**: the whole interval below 0.
- **Tie**: anything else, including a gain that is real but smaller than 3 points.

If C against A is a tie, the headline says that the fine-tune did not show a gain.

**Gap closed** is (C - A) / (E - A) with a bootstrap interval. It is reported only if E is at least 5 points above A with the whole interval above 0. Otherwise the statement is that there was no clear gap to close.

"Reading the failure helps" is claimed only if D also beats D0 by the win rule.

### What 541 problems can show

| Problems | Smallest difference found 8 times in 10, if 15 / 25 / 35% of the outcomes change |
| --- | --- |
| 541 | 4.7 / 6.0 / 7.1 points |
| 163 | 8.5 / 10.9 / 12.9 points |
| 60 | 14 / 18 / 21 points |

So only a difference of roughly 5 to 7 points is found reliably. Training on the model's own answers may well gain less, and **a tie is a likely and legitimate outcome**. The invented set shows a direction at best and never decides anything.

## Retention check

IFEval, 541 prompts at revision `966cd89545d6b6acfd7638bc708b98261ca58e84`, scored by its own rules without a judge model: the share of prompts with every instruction followed (strict). Greedy, thinking off, at most 1,280 new tokens. It is run for A and for C after the test runs. General ability counts as **retained** if the lower end of the paired 95% interval of C minus A is above -5 points. If not, the model card says so at the top.

## Training

Only the validation set may be used to choose between runs, and only as written here.

### Samples

- **Problems**: all 8,496 of the training pool. Prompt, temperature 0.7, top-p 0.8, top-k 20 and the limit of 768 tokens as in the evaluation. No solution from any other model is used.
- **Stage 1**: 8 samples for every problem.
- **Stage 2**: 32 more samples for every problem that at most 4 of the first 8 solve. This is where the model has something to learn.
- A sample is **verified** if it passes all asserts of its problem in the sandbox and did not hit the token limit. Every sample that is kept is run a second time on another machine with `sandbox-exec`, and dropped if the two runs disagree.

### Examples

- Up to **4** examples from a problem that at least one of the first 8 samples fails. Exactly **1** from a problem that all 8 solve.
- They must be different programs. Samples are taken in order, and one is skipped if its syntax tree without docstrings shares 90% or more of its code tokens with an example already taken.
- Answers over 400 tokens are left out.
- At most **6,000** examples. Problems that are not always solved come first: one example from each, then a second from each, and so on. Problems that are always solved fill the rest, in file order.
- The training answer is the extracted code in one Python block, the form the prompt asks for.
- The finished set is checked against all test problems, the invented problems and the validation set again, with the four overlap rules, using the kept answers themselves for the fourth. Every hit is removed.

The code is `src/honellm/training_set.py`.

### Runs

- **LoRA**: rank 16, alpha 32, dropout 0.05, on the attention and feed-forward projections. float16 weights, adapter in float32, loss on the answer only.
- **Optimizer**: AdamW, weight decay 0.01, warm-up over 5% of the steps and then a linear decrease to 0, gradient norm cut at 1.0, batch size 16, 2 epochs, seed 13.
- At most three configurations:
  1. learning rate 2e-4
  2. learning rate 1e-4
  3. learning rate 2e-4, only examples from problems that are not always solved
- **Choice**: the candidates are the adapters after epoch 1 and epoch 2 of each configuration. The one with the highest pass@1 of the first answer on the validation set is used. If equal, the one with the lower validation loss, then the earlier epoch, then the lower configuration number. Validation loss is the mean loss per answer token on the base model's own verified answers to the validation problems, chosen by the rules above from 8 samples each. These answers are never trained on.
- Every configuration is reported, also the rejected ones. Picking the best of six candidates on 200 problems flatters the winner's validation score, so that score is not a result.
- For the evaluation the adapter is merged into the float16 weights, so all models run in the same way.

## Overlap with the training data

The training pool comes from the generic part of OpenCodeInstruct. A problem is removed if it shares a run of 10 words with an evaluation problem (8 words for the invented set), contains half of its 5-word runs, uses the same function name, or if its stored solution passes the asserts of one of the 5 most similar evaluation problems. Every flag counts, also the false alarms. [docs/DATA.md](docs/DATA.md) has every step.

| Checked against | Problems checked | Flagged and removed by text rules |
| --- | --- | --- |
| HumanEval, HumanEval+, MBPP (all splits), MBPP+ | 32,444 | 4,308 |
| Invented set | 28,136 | 2 |
| Validation set | 27,898 | 16,560 |

Of the 10,130 problems that were left with usable asserts, the behaviour check removed another 1,634. **8,496 problems remain** as the training pool, and 200 are the validation set. No split of MBPP is used for training.

In a sample of 50 pool problems read by hand, 3 were close in topic to a benchmark problem but asked for something different in detail.

The honest wording is "no training problem matches an evaluation problem under these checks". It does not mean that there is no overlap in meaning. It also says nothing about what the models saw in pretraining: HumanEval and MBPP are public since 2021, and all three models may know them. Only the invented set is certain to be unseen.

## When to stop

1. **No gap.** Before generation, A and E are run on the validation set. If E is not at least 5 points ahead, stop and rethink the question. With 200 problems this is a coarse check. It uses the validation set so that the test set stays untouched until the end.
2. **Too few examples.** Measured on the first 500 problems as soon as stage 1 is checked, and again on the whole pool after stage 2. Stop if fewer than 50% of the problems have a verified answer, or if fewer than 3,000 examples are projected for the whole pool. **3,000 is the minimum for training.**
   **Too few that teach anything.** Stop after stage 2 if fewer than 1,000 examples come from problems that are not always solved.
3. **Bad tests.** 50 verified answers are read by hand. If more than 10% are wrong for their problem, fix the filter first.
4. **Time.** If generation projects to more than 15 GPU hours, cut problems, not samples, but not below the minimum of point 2.
5. **Training.** If no candidate reaches the base model's pass@1 on the validation set, training stops there and this is reported.

## Order

Validation runs of A and E, then of B, B0 and F to check the loop from end to end, generation, training, choice on validation, validation runs of C, D and D0 with the chosen adapter, then the test sets once for all conditions, then the retention check. No test result is looked at before the adapter is chosen. Nothing is chosen, edited or rerun because of a test result. A run that crashes is continued or restarted with the same settings.

## Limits known in advance

- One training run with one seed. Variation between runs is not measured.
- The training problems and their asserts were written by larger Qwen models, and some asserts may be wrong.
- The validation set comes from the same source as the training problems. Its scores say little about the benchmarks and are only used for choices.
- The base model is from 2025. Newer small models score higher.
- Only short, function-level Python in English.
- The app will serve a quantized version. These results do not cover it.

## Change log

Changes after the first commit of this plan and before the first validation or test run are listed here, each in its own commit. After that run, differences go to `DEVIATIONS.md` and this file stays as it is.

1. **24 December 2026, sandbox layer and engine.** A small pilot on 40 training problems, with no validation or test problem, showed that the Linux machine used for the runs blocks both `bwrap` and `unshare`. The plan assumed that one of them would work there. Answers are therefore scored with the time and memory limits only, on a throwaway machine without credentials and with network access switched off. This does not change what counts as a pass: the pilot's first 160 answers got the same verdicts there and on a Mac with `sandbox-exec`. The engine for all conditions is vLLM 0.35.0 with torch 2.14.0, which the pilot showed to work on a T4.
2. **24 December 2026, faulty benchmark problems.** The plan kept three problems whose own solution fails or is slow and counted them for everybody. They are now treated by the rule under "Known faults in the benchmarks", which was applied to the results of the benchmarks' own solutions on Linux. HumanEval/32 is excluded, the check of MBPP/590 is corrected, and two slow problems get a longer time limit. The primary set shrinks from 542 to 541 problems. No model had been run on any of them.
3. **24 December 2026, invented problems audited and frozen.** Every prompt was searched for on the web. 10 problems were close to published tasks and were replaced by new ones of the same topic and level. The prompts of the other 50 were made more precise, so that the text alone decides every hidden test; their tests, examples and solutions did not change. All 60 reference solutions pass, all 180 wrong solutions fail, and no prompt shares 8 words in a row with a benchmark, the training pool or the validation set. The training pool and the validation set were checked again with all four overlap rules against the new version, without a hit. The checksum of the frozen file is `614f3b6451e95041110a77be8648423db88aa74200c39b7b67777de09b74d5dd`. No model had been run on any version.
4. **24 December 2026, choice of training examples.** The pilot showed that the base model solves most problems either always or never: of 40 problems, all 4 samples solved 22 and none solved 14. Examples from always solved problems teach little. The plan now uses the whole pool instead of 6,000 problems, spends extra samples on the problems the model rarely solves, prefers their answers, and adds a second stop rule for them. The training choice is spelled out in full, with at most three configurations instead of two. The learning setup itself did not change. This was written before any validation run, any generation beyond the pilot and any training.
