# HoneLLM

Fine-tune a small general-purpose model to write better Python, using only its own answers that passed real tests, and give it a terminal app with a repair loop.

**Small model. Real tests. Three chances to fix it.**

The question is whether training on its own verified answers improves the model, and how much the repair loop adds. The original goal of closing the gap to a code model of similar size was dropped, because the base model matched that reference on the validation problems.

Status: work in progress. There are no results yet.

- [EVAL_PLAN.md](EVAL_PLAN.md): the questions, tests and decision rules, fixed before any model was run
- [DEVIATIONS.md](DEVIATIONS.md): everything that differs from that plan, with reasons and numbers
- [docs/DATA.md](docs/DATA.md): where the problems come from and how overlap is removed
- [docs/SANDBOX.md](docs/SANDBOX.md): how model-written code is run, and what that does not protect against
- [docs/DECISIONS.md](docs/DECISIONS.md): what was chosen and why

## Run the app

A terminal app for macOS and Linux. You describe one Python function and give a few examples. The model writes it, the code runs in a sandbox on your examples, and the model gets up to three repairs.

You need Python 3.11 or newer, the `llama-server` program of [llama.cpp](https://github.com/ggml-org/llama.cpp), and the model as a GGUF file. The model file is not published yet.

```bash
pip install -e '.[app]'
honellm --model path/to/honellm-f16.gguf --server path/to/llama-server
```

Both paths can also be set as `HONELLM_MODEL` and `HONELLM_SERVER`, or in `~/.config/honellm/config.toml`. `honellm --help` explains every option.

Examples go one per line, as `add(1, 2) -> 3` or `assert add(1, 2) == 3`. "Passed" means that your own examples passed, nothing more. Without examples the result is "not verified".

It is a small tool with clear limits: Python only, one function at a time, and a 1.7B model makes mistakes, also in code that passes your examples. On a 2014 laptop processor it writes about 5.6 tokens per second and the server needs about 3.9 GB of memory. The sandbox is a safety measure, not a security boundary: read [docs/SANDBOX.md](docs/SANDBOX.md) first.

## Run the checks

Python 3.11 or newer.

```bash
pip install -e '.[app,data,dev]'
ruff check . && pytest
```

CI runs these on Linux. The macOS sandbox tests (`sandbox-exec`) are run locally on a Mac.

## Licence

MIT for the code ([LICENSE](LICENSE)). Training problems come from [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) by NVIDIA (CC BY 4.0). The base model, the benchmarks and the training problems are not part of this repository and keep their own terms.
