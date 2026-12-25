"""Train a LoRA adapter on the base model's own verified answers. Resumable.

python -m honellm.train --run 1 --data train.jsonl --val val.jsonl --out out/run1 [--weights <base>]
python -m honellm.train --merge out/run1/epoch1 --out out/merged [--weights <base>]

The loss covers the answer tokens only, and the prompt tokens are exactly those of the evaluation.
The state is saved every few steps. The same command continues from it with the same result.
"""

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from honellm.data import sha256
from honellm.generate import source
from honellm.problems import ROOT, read_jsonl
from honellm.results import save_json

CONFIG = ROOT / "configs" / "train.json"


def config(run):
    cfg = json.loads(CONFIG.read_text())
    return cfg | cfg.pop("runs")[run]


def encode(tokenizer, row):
    """Prompt and answer are tokenized separately, as the prompt stands alone in the evaluation."""
    chat = [{"role": "user", "content": row["prompt"]}]
    prompt = tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ask, answer = (
        tokenizer(text, add_special_tokens=False)["input_ids"]
        for text in (prompt, row["answer"] + tokenizer.eos_token)
    )
    return {"input_ids": ask + answer, "labels": [-100] * len(ask) + answer}


def collate(rows, pad):
    width = max(len(r["input_ids"]) for r in rows)

    def fill(key, value):
        return torch.tensor([r[key] + [value] * (width - len(r[key])) for r in rows])

    mask = torch.tensor([[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in rows])
    return {"input_ids": fill("input_ids", pad), "labels": fill("labels", -100), "attention_mask": mask}


def batches(examples, size, seed):
    """Shuffled batches of similar length, to waste less time on padding."""
    rng = random.Random(seed)
    index = list(range(len(examples)))
    rng.shuffle(index)
    out = []
    for i in range(0, len(index), size * 50):
        block = sorted(index[i : i + size * 50], key=lambda j: len(examples[j]["input_ids"]))
        out += [block[k : k + size] for k in range(0, len(block), size)]
    rng.shuffle(out)
    return [[examples[j] for j in b] for b in out]


def loss_sum(model, rows, pad, device, amp):
    """Summed loss over the answer tokens, and their number. Logits are built only where an answer
    token is predicted: those of every position do not fit in 16 GB."""
    batch = {k: v.to(device) for k, v in collate(rows, pad).items()}
    target = batch["labels"][:, 1:]
    keep = (target != -100).any(0).nonzero().squeeze(1)
    with torch.autocast(device, dtype=torch.float16, enabled=amp):
        logits = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], logits_to_keep=keep
        ).logits
    loss = torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1), target[:, keep].flatten(), ignore_index=-100, reduction="sum"
    )
    return loss, int((target != -100).sum())


@torch.no_grad()
def validation_loss(model, examples, size, pad, device, amp):
    """Mean loss per answer token."""
    model.eval()
    parts = [loss_sum(model, examples[i : i + size], pad, device, amp) for i in range(0, len(examples), size)]
    model.train()
    return sum(x.item() for x, _ in parts) / sum(n for _, n in parts)


def save_state(path, **state):
    part = path.with_suffix(".part")
    torch.save(state, part)
    os.replace(part, path)  # a stop while writing leaves the old state in place


def train(model, examples, val, cfg, pad, out, log):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    model.to(device).train()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert all(p.dtype == torch.float32 for p in params.values())  # only the frozen weights are float16
    optimizer = torch.optim.AdamW(params.values(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    per_epoch = math.ceil(len(examples) / cfg["batch_size"])
    total = per_epoch * cfg["epochs"]
    warmup = max(1, int(total * cfg["warmup_share"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total - s) / max(1, total - warmup)),
    )
    scaler = torch.amp.GradScaler(device, enabled=amp)
    state_file, step, spent = out / "state.pt", 0, 0.0
    if state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        step, spent = state["step"], state["seconds"]
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(state["adapter"][n])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if amp:
            torch.cuda.set_rng_state(state["cuda rng"])
        log({"resumed at step": step})
    start = time.monotonic() - spent
    while step < total:
        epoch, place = divmod(step, per_epoch)
        for rows in batches(examples, cfg["batch_size"], cfg["seed"] + epoch)[place:]:
            tokens = sum(sum(x != -100 for x in r["labels"]) for r in rows)
            running = 0.0
            for i in range(0, len(rows), cfg["micro_batch"]):
                loss, _ = loss_sum(model, rows[i : i + cfg["micro_batch"]], pad, device, amp)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"loss is not finite at step {step}")
                scaler.scale(loss / tokens).backward()
                running += loss.item() / tokens
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params.values(), cfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            seconds = time.monotonic() - start
            if step % cfg["log_every"] == 0 or step == total:
                log({"step": step, "of": total, "loss": running, "lr": scheduler.get_last_lr()[0],
                     "seconds": round(seconds)})  # fmt: skip
            if step % per_epoch == 0:
                model.save_pretrained(out / f"epoch{epoch + 1}")
                loss = validation_loss(model, val, cfg["micro_batch"], pad, device, amp)
                log({"epoch": epoch + 1, "step": step, "validation loss": loss, "seconds": round(seconds)})
            if step % cfg["checkpoint_every"] == 0 or step % per_epoch == 0:
                save_state(state_file, step=step, seconds=time.monotonic() - start,
                           adapter={n: p.detach().cpu() for n, p in params.items()},
                           optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                           scaler=scaler.state_dict(), rng=torch.get_rng_state(),
                           **({"cuda rng": torch.cuda.get_rng_state()} if amp else {}))  # fmt: skip


def load_base(weights):
    name, revision = source("base", weights)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    # without use_kernels=False the library would fetch and use other GPU code when training starts
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, use_kernels=False)
    return model, name, revision


def run(cfg, data, val, out, weights=None, label=""):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model, name, revision = load_base(weights)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    rows = [r for r in read_jsonl(data) if cfg["always_solved"] or not r["always solved"]]
    examples = [encode(tokenizer, r) for r in rows]
    val_examples = [encode(tokenizer, r) for r in read_jsonl(val)]
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    def log(entry):
        print(entry, flush=True)
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    log({"examples": len(examples), "validation examples": len(val_examples),
         "longest": max(len(e["input_ids"]) for e in examples),
         "tokens": sum(len(e["input_ids"]) for e in examples)})  # fmt: skip
    train(model, examples, val_examples, cfg, tokenizer.pad_token_id, out, log)
    cuda = torch.cuda.is_available()
    save_json(out / "run.json", {
        "run": label, "config": cfg, "examples": len(examples), "validation examples": len(val_examples),
        "inputs": {"train": sha256(data), "validation": sha256(val)},
        "log": read_jsonl(out / "log.jsonl"), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "peak GPU memory GB": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
    })  # fmt: skip


def merge(adapter, out, weights=None):
    """The base model with the adapter added into its weights, so it runs like any other model."""
    model, name, revision = load_base(weights)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    model.save_pretrained(out)
    if weights:  # the very same tokenizer files
        for f in Path(weights).iterdir():
            if f.name.startswith(("tokenizer", "vocab", "merges", "chat_template")):
                shutil.copy(f, out)
    else:
        AutoTokenizer.from_pretrained(name, revision=revision).save_pretrained(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", choices=json.loads(CONFIG.read_text())["runs"])
    ap.add_argument("--merge", metavar="ADAPTER", help="merge this adapter instead of training")
    ap.add_argument("--data")
    ap.add_argument("--val")
    ap.add_argument("--weights", help="local folder with the pinned base model")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.merge:
        merge(args.merge, args.out, args.weights)
    elif args.run and args.data and args.val:
        run(config(args.run), args.data, args.val, args.out, args.weights, args.run)
    else:
        ap.error("give --merge, or --run with --data and --val")


if __name__ == "__main__":
    main()
