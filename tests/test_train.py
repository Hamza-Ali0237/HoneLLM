"""Training on a CPU with a tiny random model and the real tokenizer. Needs the `train` extra."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from honellm import train as t  # noqa: E402
from honellm.generate import MODELS  # noqa: E402
from honellm.problems import write_jsonl  # noqa: E402

CFG = t.config("1") | {"batch_size": 4, "micro_batch": 2, "learning_rate": 0.02, "epochs": 2,
                       "checkpoint_every": 2, "log_every": 1}  # fmt: skip


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    folder = tmp_path_factory.mktemp("base")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, tie_word_embeddings=True, initializer_range=0.3,
    )  # fmt: skip
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(folder)
    name, revision = MODELS["base"]
    transformers.AutoTokenizer.from_pretrained(name, revision=revision).save_pretrained(folder)
    rows = [{"prompt": f"Add {i}." + " Please." * i, "answer": f"```python\ndef f():\n    return {i}\n```",
             "always solved": i % 3 == 0} for i in range(14)]  # fmt: skip
    write_jsonl(folder / "train.jsonl", rows)
    write_jsonl(folder / "val.jsonl", rows[:3])
    return folder


def weights(folder):
    from safetensors.torch import load_file

    return load_file(folder / "adapter_model.safetensors")


def test_only_the_answer_is_learned(base):
    tok = transformers.AutoTokenizer.from_pretrained(base)
    x = t.encode(tok, {"prompt": "Add 1.", "answer": "```python\npass\n```"})
    learned = [i for i, y in zip(x["input_ids"], x["labels"], strict=True) if y != -100]
    assert tok.decode(learned) == "```python\npass\n```<|im_end|>"
    asked = tok.decode(x["input_ids"][: -len(learned)])
    assert asked.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and "Add 1." in asked


def test_loss_matches_the_plain_formula(base):
    model, *_ = t.load_base(base)
    tok = transformers.AutoTokenizer.from_pretrained(base)
    rows = [t.encode(tok, {"prompt": "a b " * k, "answer": "x " * (4 - k)}) for k in (1, 3)]
    loss, n = t.loss_sum(model, rows, tok.pad_token_id, "cpu", False)
    plain = 0.0
    for r in rows:
        ids, labels = torch.tensor([r["input_ids"]]), torch.tensor([r["labels"]])
        plain += model(input_ids=ids, labels=labels).loss.item() * int((labels[:, 1:] != -100).sum())
    assert n == sum(x != -100 for r in rows for x in r["labels"])
    assert loss.item() == pytest.approx(plain, rel=1e-4)


def test_train_stop_resume_and_merge(base, tmp_path, monkeypatch):
    files = base / "train.jsonl", base / "val.jsonl"
    t.run(CFG, *files, tmp_path / "whole", base)
    info = json.loads((tmp_path / "whole" / "run.json").read_text())
    losses = [e["loss"] for e in info["log"] if "loss" in e]
    val = [e["validation loss"] for e in info["log"] if "validation loss" in e]
    assert len(losses) == 8 and losses[-1] < losses[0] and len(val) == 2 and val[1] < val[0]

    # stopped at step 6, continued from the state of step 4
    save = t.save_state

    def stop(path, **state):
        if state["step"] > 4:
            raise KeyboardInterrupt
        save(path, **state)

    monkeypatch.setattr(t, "save_state", stop)
    with pytest.raises(KeyboardInterrupt):
        t.run(CFG, *files, tmp_path / "parts", base)
    monkeypatch.setattr(t, "save_state", save)
    t.run(CFG, *files, tmp_path / "parts", base)
    one, two = weights(tmp_path / "whole" / "epoch2"), weights(tmp_path / "parts" / "epoch2")
    assert one.keys() == two.keys() and all(torch.equal(one[k], two[k]) for k in one)
    first = weights(tmp_path / "whole" / "epoch1")
    assert any(not torch.equal(first[k], one[k]) for k in one)

    t.merge(tmp_path / "whole" / "epoch2", tmp_path / "merged", base)
    tok = transformers.AutoTokenizer.from_pretrained(tmp_path / "merged")
    ids = tok("def f():", return_tensors="pt")["input_ids"]
    plain, *_ = t.load_base(base)
    merged, *_ = t.load_base(tmp_path / "merged")
    with torch.no_grad():
        adapted = t.PeftModel.from_pretrained(t.load_base(base)[0], tmp_path / "whole" / "epoch2").eval()
        want, got, before = (m(input_ids=ids).logits for m in (adapted, merged, plain))
    assert torch.allclose(want, got, atol=1e-3) and not torch.allclose(before, got, atol=1e-3)


def test_third_run_leaves_out_always_solved_problems(base, tmp_path):
    t.run(CFG | {"always_solved": t.config("3")["always_solved"], "epochs": 1},
          base / "train.jsonl", base / "val.jsonl", tmp_path, base)  # fmt: skip
    assert json.loads((tmp_path / "run.json").read_text())["examples"] == 9
