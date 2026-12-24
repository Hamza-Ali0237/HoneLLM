# Data

## Training problems

[OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) by NVIDIA, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`, described in [Ahmad et al., 2025](https://arxiv.org/abs/2504.04030).

**Changes made here:** only problem texts and asserts of the `generic` part are used, from 3 of the 50 files. They are filtered, de-duplicated and split as described below. NVIDIA does not endorse this project.

The questions, the solutions and the tests of that dataset were written by larger Qwen models (Qwen2.5-Coder-32B-Instruct and Qwen2.5-32B-Instruct). **The solutions are not used for training.** They are run in the sandbox to see whether the asserts can be passed and whether a problem is a benchmark problem in other words, and they are not written to any output.

## Steps

`python -m honellm.data --raw <raw> --out <data>` downloads the pinned files, checks their checksums and does the following, always in the same order with seed 13.

| Step | Problems left | Removed |
| --- | --- | --- |
| Generic problems in the 3 files | 126,869 | |
| The source says that its solution passes every assert | 47,817 | 79,052 |
| One function called by all asserts, at least 6 different asserts | 37,704 | 10,113 |
| Near-duplicates of each other (half of the 5-word runs in common) | 32,444 | 5,260 |
| Flagged by text rules 1 to 3 against HumanEval, HumanEval+, MBPP and MBPP+ | 28,136 | 4,308 |
| Flagged by text rules 1 to 3 against the invented set | 28,134 | 2 |
| Validation set: the first 200 that pass every check | 27,898 | 236 |
| Flagged by text rules 1 to 3 against the validation set | 11,338 | 16,560 |
| Asserts fail in our sandbox | 10,836 | 502 |
| A constant answer such as `None` or `0` passes all asserts | 10,130 | 706 |
| Flagged by rule 4 against the benchmarks, the invented set or the validation set | **8,496** | 1,634 |

**Asserts that pass or fail by chance.** These 8,496 problems and the validation set were then checked with `python -m honellm.flaky`. Every stored solution was run five times in new processes, with other hash seeds, random states and addresses, and at three other dates if it could read the clock. A problem was removed if the outcome of any assert changed, or if its asserts use the clock, random values, the order of a set, `id` or `hash`. That removed 58 problems from the pool and none from the validation set. **The training pool is the remaining 8,438 problems.** The solutions of the 541 test problems and the 60 invented problems went through the same check, and none was flagged.

Five runs do not find everything: an assert that fails once in 20 runs has a good chance of passing all of them.

A problem is flagged against another set if any of these holds:

1. they share a run of 10 words (8 words against the invented set)
2. it contains at least half of the other problem's 5-word runs
3. the function has the same name, ignoring case and underscores
4. its stored solution passes the asserts of one of the 5 most similar problems of that set, by TF-IDF (for HumanEval, the first 8 inputs of the HumanEval+ script)

The invented set was revised after these steps, and 10 of its problems were replaced. The pool and the validation set were then checked again with all four rules against the final version. Nothing was flagged, so both stayed the same.

Every flagged problem is removed. Many flags are false alarms, and none are rescued: there are more problems than needed. Against the validation set most flags come from phrases that the source uses again and again ("write a function that takes a list of integers and returns"). So the pool contains fewer problems with standard wording than the source does.

**What is left.** The nearest benchmark problem of 50 randomly chosen pool problems was read, one by one. 47 are clearly different tasks. 3 are close in topic with other details: counting vowels (HumanEval/64 has a special rule for "y"), checking an e-mail address (MBPP/774 returns other values) and converting a number to binary. The rules do not catch this kind of closeness.

The counts, rules and checksums are in [`data/manifest.json`](../data/manifest.json). The pool and the validation set themselves are not in the repository.

## Test problems

| Set | Source | Licence |
| --- | --- | --- |
| HumanEval | [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval) | MIT |
| HumanEval+ | [evalplus/humanevalplus](https://huggingface.co/datasets/evalplus/humanevalplus) | Apache 2.0 |
| MBPP | [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp) | CC BY 4.0 |
| MBPP+ | [evalplus/mbppplus](https://huggingface.co/datasets/evalplus/mbppplus) | Apache 2.0, built on MBPP |
| Invented | [`data/invented.jsonl`](../data/invented.jsonl), written for this project | MIT |

HumanEval and MBPP are only used for the overlap checks, and no split of MBPP is used for training: MBPP+ mixes tasks from all of its splits. The benchmark files are downloaded, not redistributed.
