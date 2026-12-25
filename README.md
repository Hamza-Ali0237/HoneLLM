![HoneLLM. Small model. Real tests. Three chances to fix it. A harness for one Python function at a time, with sandboxed tests and up to 3 repairs, around a fine-tune of Qwen3-1.7B that tied its base model on 541 problems](docs/images/hero.png)

# HoneLLM

**Small model. Real tests. Three chances to fix it.**

HoneLLM is a small terminal harness that has a small local model write a Python function, runs it in a sandbox against your examples, and lets it repair up to 3 times. It runs on your own machine and says only what it checked: "passed 4 of 4 of your examples", never "correct".

The bundled model is a LoRA fine-tune of Qwen3-1.7B; in a pre-registered test it tied its base model, so treat it as a small local model, not an upgrade.

![The app writes a function that fails 0 of 4 examples, reads the failure and passes 4 of 4 on the first repair](docs/images/demo.gif)

*The typing in this clip is scripted. The model output and the timings are real: 54 seconds, not cut and not sped up. A repair that works is the exception, see [the 22 real tasks](#22-real-tasks).*

## Install and run

You need Python 3.11 or newer on macOS or Linux, the `llama-server` program of [llama.cpp](https://github.com/ggml-org/llama.cpp), and the model as a GGUF file. The model is published at [HumzaAli/honellm-qwen3-1.7b](https://huggingface.co/HumzaAli/honellm-qwen3-1.7b).

```bash
git clone https://github.com/Hamza-Ali0237/HoneLLM.git && cd HoneLLM
pip install -e '.[app]'
```

### Get the model

Download the f16 GGUF, about 3.45 GB, from the [Hugging Face page](https://huggingface.co/HumzaAli/honellm-qwen3-1.7b). The `hf` command comes with `pip install huggingface_hub`.

```bash
hf download HumzaAli/honellm-qwen3-1.7b gguf/honellm-f16.gguf --local-dir models
```

4-bit files are not provided, because they scored clearly lower on validation ([the numbers](#speed-memory-and-file-size)).

### Run

```bash
honellm --model models/gguf/honellm-f16.gguf --server path/to/llama-server
```

| Option | |
| --- | --- |
| `--model FILE` | the model as a GGUF file, also `HONELLM_MODEL` |
| `--server PROGRAM` | the `llama-server` program, also `HONELLM_SERVER` or on the `PATH` |
| `--server-url URL` | use a llama.cpp server that is already running, and leave it running |
| `--gpu-layers N` | layers to put on the GPU, default 0 |
| `--colors` | `auto`, `truecolor` or `256` |
| `--allow-no-isolation` | run code even if no sandbox layer works, see [docs/SANDBOX.md](docs/SANDBOX.md) |

`model` and `server` can also be set once in `~/.config/honellm/config.toml`.

The app starts its own model server on `127.0.0.1` and stops it when it closes. It makes no other network calls. The one exception is yours to make: with `--server-url` it talks to the address you give, and that can be another machine.

### Examples

One per line, in either form. They are compared with `==`, and all must call the same function.

```text
add(1, 2) -> 3
assert add(1, 2) == 3
```

### What the labels mean

| Label | Meaning |
| --- | --- |
| `Passed 4 of 4 of your examples` | your examples passed, and nothing else was checked |
| `Failed after 4 attempts` | the first answer and all 3 repairs failed at least one example |
| `Failed after 2 of 4 attempts` | the model repeated its answer, so the app stopped early |
| `Not verified` | you gave no examples, so nothing was checked |
| `self-written, unverified` | tests the model wrote for its own code, which prove little |

![The app after a repair: first try failed, repair 1 passed 4 of 4 of your examples, with the changed line marked](docs/images/repair.png)

If an example fails in every attempt, the app says that the example itself may be wrong. Here it was, on purpose:

![Failed after 2 of 4 attempts. The app asks to check the example that failed in every attempt](docs/images/wrong-example.png)

Without examples there is no result to report:

![Not verified. No examples, so nothing was checked](docs/images/not-verified.png)

## How it works

**The loop**

1. The model gets the task and your examples and writes one answer, always choosing the most likely next token.
2. The code runs in the sandbox on your examples. If all pass, the loop stops.
3. Otherwise the model sees the task, its latest code and up to 3 failed examples with what came back, and answers again. This happens at most 3 times.
4. The result is the first answer that passes everything, else the one that passed the most examples.

If the next request would be identical to the last one, the answer would be too, so the app stops there. The evaluated loop did not have this shortcut.

**The sandbox**

> Model-written code runs in a separate process with a time limit, a memory limit, a temporary folder and, where the system offers it, no network and no access to your home folder. This is a safety measure against mistakes in a research demo. It is not a security boundary, and it will not stop code that is written to attack your machine. Do not point it at a model or a prompt you do not trust. If you need real isolation, run it in a virtual machine.

Every run gets a new folder, a short fixed environment without your variables, a 10 second limit and a 4 GB memory limit. On top of that comes `sandbox-exec` on macOS, or `bwrap` or `unshare` on Linux. With `unshare`, your files are not protected, and the app says so. If none of the three works, the app refuses to run code unless you ask for it with a flag. A pass is counted only if every test reported back and the run reached its end, so code that exits early or prints a success line does not pass. What stays open is listed in [docs/SANDBOX.md](docs/SANDBOX.md).

**What it will not do**

- More than one function at a time, or any language but Python.
- Promise that code is right. A function can pass your examples and still be wrong. Read it before you use it.
- Work with any model you like. It was tested with one model only, and other models may need a different chat template.

It was used for real on one Intel Mac. On Linux the automatic tests run, including the sandbox, but not the app with the real model.

## 22 real tasks

These ran in the app with the real model. 6 were fixed before running, and 16 more were added to find one that a repair fixes. They were picked to be tricky, so this is **not a score**. 4 passed on the first try, **1 was fixed by a repair**, 16 failed and 1 had no examples. One of the 16 could not pass, because its example was wrong on purpose.

<details>
<summary>All 22 tasks</summary>

| Task | Result | Examples passed, attempt by attempt | Seconds |
| --- | --- | --- | --- |
| hours outside a temperature range | passed on the first try | 3 of 3 | 10.9 |
| minutes since midnight as a 12-hour time | passed on the first try | 4 of 4 | 27.5 |
| seat number to row and place, without row I | failed, stopped after 2 because the answer repeated | 3 of 4, 3 of 4 | 34.0 |
| count stitches in a nested pattern | failed after 4 attempts | 1 of 4, 1 of 4, 1 of 4, 1 of 4 | 172.0 |
| sort jars, given without examples | not verified | no examples | 24.4 |
| split a bill, with one example wrong on purpose | failed, stopped after 2 because the answer repeated | 1 of 2, 1 of 2 | 30.9 |
| day with the lowest average | passed on the first try | 4 of 4 | 18.6 |
| price by started kilogram | failed, stopped after 2 because the answer repeated | 4 of 5, 4 of 5 | 35.9 |
| next bus, or the first one tomorrow | failed, stopped after 3 because the answer repeated | 1 of 4, 2 of 4, 2 of 4 | 104.6 |
| scale the number in a recipe line | failed, stopped after 2 because the answer repeated | 3 of 4, 3 of 4 | 43.0 |
| longest practice streak with one missed day | failed, stopped after 2 because the answer repeated | 3 of 4, 3 of 4 | 45.0 |
| late fee between two dates | failed, stopped after 2 because the answer repeated | 2 of 3, 2 of 3 | 46.9 |
| add up song lengths | failed, stopped after 3 because the answer repeated | 1 of 4, 1 of 4, 1 of 4 | 121.8 |
| longest dry spell with broken days | passed on the first try | 4 of 4 | 21.2 |
| first name and one letter | failed, stopped after 2 because the answer repeated | 1 of 4, 1 of 4 | 31.9 |
| free lockers as short ranges | failed, stopped after 3 because the answer repeated | 1 of 4, 1 of 4, 1 of 4 | 91.3 |
| average speed | failed, stopped after 3 because the answer repeated | 1 of 3, 2 of 3, 2 of 3 | 38.2 |
| plants marked with # in a note | failed, stopped after 2 because the answer repeated | 1 of 3, 1 of 3 | 22.4 |
| three fastest runners | failed, stopped after 2 because the answer repeated | 2 of 3, 2 of 3 | 25.9 |
| cans of paint for a wall | **passed on repair 1** | 0 of 4, 4 of 4 | 30.4 |
| add up weights in kg and g | failed, stopped after 3 because the answer repeated | 1 of 3, 1 of 3, 1 of 3 | 55.1 |
| letter for a quiz result | failed, stopped after 2 because the answer repeated | 2 of 4, 2 of 4 | 38.4 |

</details>

## Speed, memory and file size

Measured on a laptop processor from 2014 (Intel Core i7-4870HQ, 4 threads, no GPU), on validation problems:

| File | Size | Passed, 40 problems | Same code as full precision | Passed, all 200 | Tokens per second | Highest memory |
| --- | --- | --- | --- | --- | --- | --- |
| full precision, not a GGUF | | 33 | | 146 | | |
| Q4_K_M | 1.11 GB | 29 | 11 of 40 | 134 | 14.9 | 2,300 MB |
| Q5_K_M | 1.26 GB | 27 | 17 of 40 | not run | 12.9 | 1,802 MB |
| Q8_0 | 1.83 GB | 30 | 32 of 40 | not run | 9.7 | 2,353 MB |
| **f16, the default** | 3.45 GB | 32 | 39 of 40 | 144 | 5.7 | 3,887 MB |

**Do not use the 4-bit file.** On all 200 validation problems it passed 134, against 146 at full precision: -6.0 points (-12.0 to 0.0). The cause is the compression: the prompts are identical, and the merged weights give the same answers at full precision. The f16 file passed 144 of 200, -1.0 points (-2.5 to 0.0), so the app serves that one. The cost is speed. Over all 200 it wrote a median of 5.6 tokens per second, with 18.5 seconds for a typical answer and 95 seconds for the slowest. Memory stayed between 3,857 and 3,874 MB over 36 requests in a row.

The size was chosen by a rule fixed before the runs. Q5_K_M and Q8_0 missed it on the 40 problems and were not run on all 200, so nothing is claimed about them there.

## Measured

Two questions, with the rules committed before any model saw a validation or test problem ([EVAL_PLAN.md](EVAL_PLAN.md)):

1. How much does the repair loop add?
2. Does fine-tuning Qwen3-1.7B on its own answers that passed real tests improve it?

**The repair loop** gives a small measurable gain: +2.2 points for the base and +2.6 for the fine-tune. Both are below the 3 points that the plan asks for, so both count as ties.

**The fine-tune did not show a gain.** It passed 292 of 541 problems and the base 291: +0.2 points (-1.3 to +1.7), a tie.

Passed problems with percentages and 95% Wilson intervals. The reference is Qwen2.5-Coder-1.5B-Instruct, a model of similar size that was pretrained on far more code. It is a yardstick, not a like-for-like opponent.

| | Condition | HumanEval+ and MBPP+, 541 problems | Invented, 60 problems |
| --- | --- | --- | --- |
| A | base | 291, 53.8% (49.6 to 57.9) | 14, 23.3% (14.4 to 35.4) |
| B | base + repair loop | 303, 56.0% (51.8 to 60.1) | 14, 23.3% (14.4 to 35.4) |
| B0 | base + retries without feedback | 305, 56.4% (52.2 to 60.5) | 15, 25.0% (15.8 to 37.2) |
| C | fine-tune | 292, 54.0% (49.8 to 58.1) | 14, 23.3% (14.4 to 35.4) |
| D | fine-tune + repair loop | 306, 56.6% (52.4 to 60.7) | 14, 23.3% (14.4 to 35.4) |
| D0 | fine-tune + retries without feedback | 307, 56.7% (52.5 to 60.9) | 18, 30.0% (19.9 to 42.5) |
| E | reference code model | 342, 63.2% (59.1 to 67.2) | 14, 23.3% (14.4 to 35.4) |
| F | reference code model + repair loop | 348, 64.3% (60.2 to 68.2) | 14, 23.3% (14.4 to 35.4) |

The 541 problems are the primary result. The 60 invented ones are secondary: the scores are low, the intervals are wide, and they decide nothing.

| | A | B | B0 | C | D | D0 | E | F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HumanEval+, 163 problems | 89 | 91 | 95 | 89 | 93 | 99 | 102 | 103 |
| MBPP+, 378 problems | 202 | 212 | 210 | 203 | 213 | 208 | 240 | 245 |

### Paired comparisons on the 541 problems

By the plan, a **win** needs at least 3 points and a whole 95% interval above 0, a **loss** needs the whole interval below 0, and everything else is a **tie**, also a real gain of less than 3 points. Only the first three comparisons are primary. "Only one side passes" counts the problems that one condition passes and the other does not.

| Comparison | Passed | Difference in points (95% interval) | Only one side passes | Verdict | What the interval shows |
| --- | --- | --- | --- | --- | --- |
| **C against A**, primary | 292 against 291 | +0.2 (-1.3 to +1.7) | 9 and 8 | tie | The interval includes 0: no difference was measured. |
| **B against A**, primary | 303 against 291 | +2.2 (+1.1 to +3.5) | 12 and 0 | tie | The gain is measurable, but smaller than the 3 points fixed in advance. |
| **D against C**, primary | 306 against 292 | +2.6 (+1.3 to +4.1) | 14 and 0 | tie | The same picture for the fine-tune: measurable, below 3 points. |
| B against B0 | 303 against 305 | -0.4 (-2.0 to +1.3) | 9 and 11 | tie | Seeing the failure did not measurably beat plain retries. |
| D against D0 | 306 against 307 | -0.2 (-1.7 to +1.3) | 8 and 9 | tie | The same for the fine-tune. |
| E against A | 342 against 291 | +9.4 (+5.4 to +13.5) | 87 and 36 | win | The reference is clearly ahead of the base. |
| C against E | 292 against 342 | -9.2 (-13.3 to -5.2) | 38 and 88 | loss | The fine-tune is clearly behind the reference. |
| D against E | 306 against 342 | -6.7 (-10.5 to -2.8) | 41 and 77 | loss | Even with the loop, the fine-tune stays behind. Not a like-for-like comparison. |
| D against B | 306 against 303 | +0.6 (-0.9 to +2.0) | 10 and 7 | tie | No difference was measured between the two models with the loop. |
| F against E | 348 against 342 | +1.1 (+0.4 to +2.0) | 6 and 0 | tie | A small measurable gain for the reference too, below 3 points. |

## What I found, honestly

- **The fine-tune is a tie.** 428 of its 541 first answers contain exactly the same code as the base model's. Training on answers the model could already give changed little.
- **The loop helps a little, and reading the failure is not shown to help.** Up to 3 plain retries without any feedback did as well as the repairs: 305 against 303 for the base, 307 against 306 for the fine-tune. When asked to repair, the base returned the same code in 477 of 543 repairs and the fine-tune in 458 of 538.
- **The code model is clearly ahead** on the test set, by 9.4 points over the base (+5.4 to +13.5). On the 60 invented problems all three models passed 14 on the first answer.
- **The validation set misled me.** The first goal was to close the gap to that code model. The plan had a gate: go on only if the code model leads by 5 points on 200 validation problems. It did not lead there (138 against 145), so the goal was dropped and I overrode the stop. On the test set the gap was there after all. The validation problems come from the same source as the training problems and are a different kind of task. They also made the loop look better: +4.5 and +4.0 points there, +2.2 and +2.6 on the test set.
- **General ability was kept.** On IFEval, which tests following instructions, the base passed 367 of 541 prompts and the fine-tune 370: +0.6 points (-1.7 to +2.8). The rule was a lower end above -5.
- **Some training answers are wrong.** 50 of the 4,610 training examples were read one by one, and 6 were wrong for their problem although they passed its tests: 12%, with an interval of 5.6 to 23.8. Among 20 harder ones it was 3 (15%, 5.2 to 36.0). Another 430 examples could not be compared with the dataset's own solution.
- **Two stop rules fired and I overrode both:** the gate above, and the rule against more than 10% wrong training answers. The first reading found 11 of 50 wrong. After one stricter filter, a new sample had 6 of 50 wrong, still over the limit, and I went on. [DEVIATIONS.md](DEVIATIONS.md) has the details.
- **4-bit compression cost this model about 6 points** on validation. That is why the app serves the large file.
- **One verdict depended on timing.** For the problem MBPP/392, conditions B and D end on the same slow program. It ran into the 60 second limit for B and finished in 45.7 seconds for D. I kept the verdicts as recorded, because the plan forbids reruns after a result. No verdict word changes either way.
- **The app is not exactly what was evaluated.** It serves a converted file, stops early when an answer repeats, and was not run on the test set.
- **One training run was evaluated, with one seed.** Differences between runs were not measured.
- **541 problems can only show so much.** Only a difference of roughly 5 to 7 points is found reliably, more precisely 4.7 to 7.1 depending on how many outcomes change. The tie does not prove that the two models are equal.

## How it was evaluated

- **Plan first.** The questions, conditions, prompts, scoring and decision rules were committed before the first validation run (commit `74774c9`) and not edited afterwards. That commit is in the metrics and comparison files in `results/`. Everything that went differently is in [DEVIATIONS.md](DEVIATIONS.md).
- **Test problems.** HumanEval+ (163) and MBPP+ (378). One HumanEval+ problem was excluded for every model, because even its own solution fails its tests.
- **Visible and hidden tests.** The model and the loop see only the examples that a user would see in the task. The hidden tests run once, on the final answer.
- **Pass@1.** A problem counts if the one final answer passes every hidden test. Timeouts and answers without code are fails.
- **Same settings for every model.** Greedy decoding, thinking mode off, 768 new tokens at most, float16 weights, the same prompts.
- **Scored twice.** Once on a Linux machine, then again on a Mac with `sandbox-exec`. One of 3,041 checks differed, the timing case above.
- **The adapter was chosen on validation**, from six candidates, before any test result existed. The test sets were run once.

The training set was checked against all evaluation problems by shared phrases, function names and behaviour, without a hit. That does not rule out problems with a similar meaning, and it says nothing about what the models saw in pretraining. HumanEval and MBPP have been public since 2021.

## Reproduce

The checks need no model:

```bash
pip install -e '.[app,data,dev]'
ruff check . && pytest
```

The evaluation needs a GPU, vLLM 0.35.0 and the `train` packages. `<raw>`, `<data>` and `<out>` are folders outside the repository. `--help` explains every step.

```bash
python -m honellm.data --raw <raw> --out <data>                    # training pool and validation set
python -m honellm.references --raw <raw> --out <data>/primary.jsonl
python -m honellm.generate --problems <data>/pool.jsonl --out samples.jsonl
python -m honellm.verify --problems <data>/pool.jsonl --samples samples.jsonl --out verified.jsonl
python -m honellm.training_set --problems <data>/pool.jsonl --samples samples.jsonl --verified verified.jsonl --out chosen.jsonl
python -m honellm.train --run 2 --data train.jsonl --val val.jsonl --out <out>/run2
python -m honellm.train --merge <out>/run2/epoch2 --out <out>/merged
python -m honellm.evaluate --problems <data>/primary.jsonl --model base --weights <out>/merged --label fine-tune --loops feedback retry --out <out>/finetune
python -m honellm.report --problems <data>/primary.jsonl --base <out>/base --finetune <out>/finetune --reference <out>/reference --out results/test
```

This is the outline. The base and the reference are evaluated the same way, with `--model base` or `--model reference` and without `--weights`. Between choosing the examples and training came the second round of samples, `honellm.flaky`, `honellm.differential` and `honellm.recheck`. The f16 GGUF was made from the merged weights with llama.cpp commit `e412c6f46`. The fine-tune was trained on a single T4 GPU.

## Limitations

- A research demo, not a tool to rely on. A model this small writes wrong code, also code that passes your examples.
- Python only, short functions only, instructions in English only.
- The sandbox is a safety measure and not a security boundary.
- About 12% of the training answers may be wrong, by a sample of 50.
- File formats and the choice of the adapter were measured on the validation set, which says little about the benchmarks.
- Newer small models report higher scores on these benchmarks. If you only want the best small coding model, start from one of those.

## What I would try next

Ideas, not claims:

- answers from a stronger teacher, instead of the model's own
- more varied problems, closer to what people ask for
- reinforcement learning with the tests as reward
- a fresh test set

The test set is used now. Any follow-up needs a new plan and a new test set, committed before it starts.

## Data and licences

- **Code:** MIT ([LICENSE](LICENSE)). The 60 invented problems are part of it.
- **Training problems:** [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) by NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Filtered, de-duplicated and split here, and only problem texts and asserts were used. NVIDIA does not endorse this project.
- **Benchmarks:** HumanEval (MIT), HumanEval+ and MBPP+ (Apache 2.0) and MBPP by Google Research (CC BY 4.0). They are downloaded and not part of this repository.
- **Models:** Qwen3-1.7B and Qwen2.5-Coder-1.5B-Instruct, both Apache 2.0. The weights are not part of this repository.

More: [MODEL_CARD.md](MODEL_CARD.md), [docs/DECISIONS.md](docs/DECISIONS.md), [docs/DATA.md](docs/DATA.md), [docs/SANDBOX.md](docs/SANDBOX.md).
