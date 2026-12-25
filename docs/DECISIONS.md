# Decisions

Why the project works the way it does.

## The harness is the main product, the model is an experiment

The project is presented as a small custom harness around a small local model. The terminal app with its sandboxed runs, its repair loop and its plain labels works and can be used. The fine-tune is a documented experiment that ended in a tie with its base model, so it comes second in the README, and nothing calls it an upgrade.

The order changes what comes first, not what is reported. The tie stands in the first lines of the README and of the model card.

**Cost.** The harness itself was not evaluated with users, and it was tested with one model only.

## Base model: Qwen3-1.7B

Pinned to revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, thinking mode off, Apache 2.0.

- Published coding scores leave a visible gap to a code model of similar size, and that gap was what the project set out to measure. On the validation problems there was none, so the question changed: see [DEVIATIONS.md](../DEVIATIONS.md).
- Training memory, GGUF conversion and local serving of this model are already known to work on small hardware.

**Cost.** It is a 2025 model, and newer small models score higher on the same benchmarks: the Granite 4.0 1B and Granite 4.1 3B cards already report HumanEval+ scores at or above the code reference. With one of those there would be little gap left to close. Anyone who only wants the best small coding model should start from one of them.

## Reference: Qwen2.5-Coder-1.5B-Instruct

Same family, close in size, Apache 2.0. It is a yardstick, not a competitor: it was pretrained on far more code. The 3B version has a research-only licence and is not used.

## Only the base model's own passing code is used for training

The base model writes several answers per problem, the answers are run against the problem's asserts, and only passing ones are kept. No solution written by any other model is trained on, including the solutions that ship with the problem set. That keeps the claim simple: the model learns from its own verified work.

**Cost.** Problems the model never solves contribute nothing, so the gain is probably smaller than it would be with a stronger teacher.

The problems and asserts themselves were written by larger Qwen models (see [DATA.md](DATA.md)). The solutions stored with them are run for two checks only: that the asserts can be passed at all, and that the problem is not a benchmark problem in other words.

## Problems and asserts: OpenCodeInstruct, generic part

CC BY 4.0, function-level Python with ten asserts per problem, and a documented method. The `algorithmic` part is left out because it was seeded from contest sites with unclear terms. MBPP's own train split is not used at all, because MBPP+ mixes tasks from every MBPP split.

## Test sets

- **Primary:** HumanEval+ and MBPP+ pooled, 541 problems. Each alone is too small to detect a realistic gain.
- **Validation:** 200 problems held out of the training pool, used for every choice.
- **Invented:** 60 problems written for this project. The only set certain to be unseen, and too small to decide anything.

## Benchmark problems that their own solution fails

A problem that nobody can pass says nothing about a model, and dropping problems freely would be a way to tune the result. So there is one rule for all models, fixed before any model ran on the test set: keep the problem as published if its own solution passes on Linux, correct the test script if that is enough and the intention is plain, and exclude the problem otherwise. [EVAL_PLAN.md](../EVAL_PLAN.md) has the exact wording.

- **HumanEval/32: excluded.** The published script swaps two arguments, so no answer can pass. Corrected, it still rejects the published solution on 2 inputs that do have a root. Skipping those inputs as well would mean choosing the test by what passes.
- **MBPP/590: corrected.** The script means to allow a difference of 0.000001 between floats, but its test for "is this a float" does not look inside a nested tuple. The last digit of one value differs between machines. The parts of the tuple are now compared one by one with the same tolerance.
- **MBPP/599: kept, with more time.** It is right but slow, 34 seconds on Linux. It and HumanEval/139 (12 seconds) get 240 seconds instead of 60, so that a busy machine does not decide.

**Final size of the primary test set: 541 problems**, 163 from HumanEval+ and 378 from MBPP+.

## The gate was overridden

The plan said to stop unless the code reference led the base by 5 points on validation. It did not lead (138 against 145 of 200), and the question was changed from closing that gap to two others: does training on its own verified answers help the base model, and what does the repair loop add? The full record is entry 1 of [DEVIATIONS.md](../DEVIATIONS.md).

On the test set the reference did lead, 342 against 291 of 541. The gate had been measured on problems from the training source, which are another kind of task than the benchmarks. A gate should use problems like those of the final test.

## What counts as a win

At least 3 points with the whole 95 percent interval above 0. A tie or a loss is reported the same way a win would be.

## The repair loop sees only visible examples

If the loop saw the hidden tests, part of its gain would be the tests leaking. It gets the examples a user would see in the prompt, and nothing else. "Three chances to fix it" means one first answer and up to three repairs.

## The app stops when an answer repeats

Decoding is greedy, so the same request gives the same answer. If a repair returns the same code and the same examples fail, the next request would be identical, and the app stops instead of spending the remaining repairs. The result says so: "Failed after 2 of 4 attempts".

The evaluated loop did not do this. It ran all three repairs, and most of them returned the same code again (477 of 543 for the base). Stopping early saves time and cannot lose a fix as long as decoding stays greedy.

## Tests in the app

The user can supply example tests, and these drive the loop. Without any, the code is run once and the result is marked "not verified". Tests written by the model are labelled "self-written, unverified", because a small model often writes wrong tests.

## Sandbox

Model-written code runs with resource limits plus `sandbox-exec` on macOS and `bwrap` or `unshare` on Linux. This is a safety measure for a research demo and not a security boundary. A container would isolate better but would make a terminal app much harder to start.

If none of these works on a machine, nothing is run unless that is explicitly allowed. The first pilot showed that this happens on hosted machines, and a warning alone is easy to miss.

CI tests the Linux layers. The `sandbox-exec` tests run locally on a Mac, because no hosted macOS runner ever picked the job up.

## Serving: the f16 file, not a compressed one

The 4-bit file (Q4_K_M, 1.11 GB) was the first choice. On the 200 validation problems it passed 134, against 146 at full precision, and missed the threshold that was set before the run. The prompts and the merged weights were ruled out as the cause, which leaves the compression. A rule fixed in advance then picked the f16 file, which passed 144. Entry 5 of [DEVIATIONS.md](../DEVIATIONS.md) has all numbers.

**Cost.** 3.45 GB instead of 1.11 GB, and about 5.6 tokens per second instead of about 12 on the laptop used here. Q8_0 came close to the rule and was not run on all 200, so it may be good enough. That is not known.

The server runs with `--cache-ram 0`. By default llama.cpp keeps finished prompts in RAM, and its memory grows with every request.

## Code licence: MIT

Short, permissive and compatible with the licences of the models and data used.
