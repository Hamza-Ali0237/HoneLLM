# HoneLLM

Fine-tune a small general-purpose model to write better Python, using only its own answers that passed real tests, and give it a terminal app with a repair loop.

**Small model. Real tests. Three chances to fix it.**

Status: work in progress. There are no results yet.

- [docs/DECISIONS.md](docs/DECISIONS.md): what was chosen and why

## Run the checks

Python 3.11 or newer.

```bash
pip install -e '.[data,dev]'
ruff check . && pytest
```

## Licence

MIT for the code ([LICENSE](LICENSE)). The base model, the benchmarks and the training problems are not part of this repository and keep their own terms.
