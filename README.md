# HoneLLM

Fine-tune a small general-purpose model to write better Python, using only its own answers that passed real tests, and give it a terminal app with a repair loop.

**Small model. Real tests. Three chances to fix it.**

Status: work in progress. There are no results yet.

- [EVAL_PLAN.md](EVAL_PLAN.md): the questions, tests and decision rules, fixed before any model was run
- [docs/DATA.md](docs/DATA.md): where the problems come from and how overlap is removed
- [docs/SANDBOX.md](docs/SANDBOX.md): how model-written code is run, and what that does not protect against
- [docs/DECISIONS.md](docs/DECISIONS.md): what was chosen and why

## Run the checks

Python 3.11 or newer.

```bash
pip install -e '.[data,dev]'
ruff check . && pytest
```

CI runs these on Linux. The macOS sandbox tests (`sandbox-exec`) are run locally on a Mac.

## Licence

MIT for the code ([LICENSE](LICENSE)). Training problems come from [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) by NVIDIA (CC BY 4.0). The base model, the benchmarks and the training problems are not part of this repository and keep their own terms.
