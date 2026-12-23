# Data in this folder

- `invented.jsonl`: 60 Python problems written for this project. They are original and are not copied from a benchmark, a textbook or a website. MIT, like the code. Each one has a prompt, three visible examples, hidden tests, a reference solution and three wrong solutions that the tests must reject. The expected values of the visible examples were written by hand, those of the hidden tests were computed with the reference solution.
- `invented.sha256.json`: the checksum of that file.
- `manifest.json`: counts and checksums of the training pool and the validation set, which are not stored here. See [docs/DATA.md](../docs/DATA.md).

Please do not train on `invented.jsonl`. It is a test set.
