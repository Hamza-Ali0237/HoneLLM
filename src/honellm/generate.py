"""Sample answers from a model for a file of problems. Resumable.

python -m honellm.generate --problems pool.jsonl --out samples.jsonl --samples 8 [--backend hf]

Finished problems are found in the output file and skipped, so the same command continues a run.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from honellm.problems import load, read_cache
from honellm.prompts import MAX_NEW_TOKENS, solve_message

MODELS = {
    "base": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "reference": ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "2e1fd397ee46e1388853d2af2c993145b0f1098a"),
}
# the model card's values without thinking, and no repetition penalty for any model
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.0}
GREEDY = {"temperature": 0.0, "repetition_penalty": 1.0}
SEED = 13


def source(model, weights=None):
    """Where to load from: a local folder if one is given, else the pinned revision."""
    return (str(weights), None) if weights else MODELS[model]


class VLLM:
    def __init__(self, model="base", weights=None, max_tokens=MAX_NEW_TOKENS):
        from vllm import LLM

        name, revision = source(model, weights)

        self.max_tokens = max_tokens
        # float16: the T4 has no native bfloat16
        self.llm = LLM(name, revision=revision, tokenizer_revision=revision, dtype="float16", seed=SEED,
                       max_model_len=4096, gpu_memory_utilization=0.9)  # fmt: skip

    def __call__(self, chats, n, seeds):
        from vllm import SamplingParams

        how = [SAMPLING | {"n": n, "seed": s} for s in seeds] if seeds else [GREEDY] * len(chats)
        params = [SamplingParams(max_tokens=self.max_tokens, **h) for h in how]
        outs = self.llm.chat(chats, params, chat_template_kwargs={"enable_thinking": False})
        return [[(c.text, len(c.token_ids), c.finish_reason) for c in o.outputs] for o in outs]


class Transformers:
    """Slow fallback for machines where vLLM does not run."""

    def __init__(self, model="base", weights=None, batch=8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name, revision = source(model, weights)
        self.batch = batch
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float16)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def __call__(self, chats, n, seeds):
        import torch

        how = {"do_sample": True, **SAMPLING} if seeds else {"do_sample": False, "repetition_penalty": 1.0}
        out = []
        for i in range(0, len(chats), self.batch):
            text = self.tok.apply_chat_template(
                chats[i : i + self.batch], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            x = self.tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
            x = x.to(self.model.device)
            if seeds:
                torch.manual_seed(seeds[i])
            with torch.inference_mode():
                y = self.model.generate(**x, max_new_tokens=MAX_NEW_TOKENS,
                                        num_return_sequences=n, **how)  # fmt: skip
            rows, ends = [], self.model.generation_config.eos_token_id
            for ids in y[:, x["input_ids"].shape[1] :].tolist():
                used = next((k for k, t in enumerate(ids) if t in ends), None)
                kept = ids if used is None else ids[:used]
                rows.append((self.tok.decode(kept, skip_special_tokens=True), len(kept),
                             "length" if used is None else "stop"))  # fmt: skip
            out += [rows[k : k + n] for k in range(0, len(rows), n)]
        return out


BACKENDS = {"vllm": VLLM, "hf": Transformers}


def ask(problem):
    return [{"role": "user", "content": solve_message(problem)}]


def generate(problems, out, n, backend, chunk=500, first=0, part=(0, 1)):
    """backend(chats, n, seeds) returns n (text, tokens, finish reason) for every chat. No seeds
    means greedy.

    first: number of the first sample, so that a second round continues the first one.
    part: (k, m) takes every m-th problem from the k-th on, for several GPUs.
    """
    out = Path(out)
    have = Counter(r["id"] for r in read_cache(out))
    # the seed belongs to the problem's place in the file, so resuming does not change it
    seeded = [(p, SEED * 1_000_000 + 100 * i + first) for i, p in enumerate(problems)]
    todo = [(p, s) for p, s in seeded[part[0] :: part[1]] if have[p.id] < n]
    out.parent.mkdir(parents=True, exist_ok=True)
    tokens, start = 0, time.monotonic()
    for i in range(0, len(todo), chunk):
        batch = todo[i : i + chunk]
        answers = backend([ask(p) for p, _ in batch], n, [s for _, s in batch])
        with open(out, "a") as f:
            for (p, _), samples in zip(batch, answers, strict=True):
                rows = [{"id": p.id, "sample": first + k, "text": t, "tokens": c, "finish": why}
                        for k, (t, c, why) in enumerate(samples)]  # fmt: skip
                f.write("".join(json.dumps(r) + "\n" for r in rows))
                tokens += sum(r["tokens"] for r in rows)
        print(f"generated {i + len(batch)}/{len(todo)} problems", flush=True)
    return {"problems": len(todo), "samples": n * len(todo), "tokens": tokens,
            "seconds": round(time.monotonic() - start, 1)}  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--first", type=int, default=0, help="number of the first sample")
    ap.add_argument("--part", default="0/1", help="K/M: every M-th problem, starting at K")
    ap.add_argument("--weights", help="local folder with the pinned base model")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--backend", choices=BACKENDS, default="vllm")
    ap.add_argument("--stats", help="write speed figures to this file")
    args = ap.parse_args()
    start = time.monotonic()
    backend = BACKENDS[args.backend]("base", args.weights)
    loading = round(time.monotonic() - start, 1)
    part = tuple(int(x) for x in args.part.split("/"))
    problems = load(args.problems)[: args.limit]
    stats = generate(problems, args.out, args.samples, backend, args.chunk, args.first, part)
    stats |= {"backend": args.backend, "loading seconds": loading, "sampling": SAMPLING,
              "revision": MODELS["base"][1]}  # fmt: skip
    print(json.dumps(stats))
    if args.stats:
        Path(args.stats).write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
