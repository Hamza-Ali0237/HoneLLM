"""Sample answers from the base model for a file of problems. Resumable.

python -m honellm.generate --problems pool.jsonl --out samples.jsonl --samples 8 [--backend hf]

Finished problems are found in the output file and skipped, so the same command continues a run.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from honellm.problems import load, read_jsonl
from honellm.prompts import MAX_NEW_TOKENS, solve_message

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
# the model card's values without thinking, and no repetition penalty for any model
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.0}
SEED = 13


class VLLM:
    def __init__(self):
        from vllm import LLM

        # float16: the T4 has no native bfloat16
        self.llm = LLM(MODEL, revision=REVISION, tokenizer_revision=REVISION, dtype="float16",
                       max_model_len=4096, gpu_memory_utilization=0.9)  # fmt: skip

    def __call__(self, messages, n, seeds):
        from vllm import SamplingParams

        params = [SamplingParams(n=n, seed=s, max_tokens=MAX_NEW_TOKENS, **SAMPLING) for s in seeds]
        chats = [[{"role": "user", "content": m}] for m in messages]
        outs = self.llm.chat(chats, params, chat_template_kwargs={"enable_thinking": False})
        return [[(c.text, len(c.token_ids), c.finish_reason) for c in o.outputs] for o in outs]


class Transformers:
    """Slow fallback for machines where vLLM does not run."""

    def __init__(self, batch=8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.batch = batch
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def __call__(self, messages, n, seeds):
        import torch

        out = []
        for i in range(0, len(messages), self.batch):
            chats = [[{"role": "user", "content": m}] for m in messages[i : i + self.batch]]
            text = self.tok.apply_chat_template(
                chats, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            x = self.tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
            x = x.to(self.model.device)
            torch.manual_seed(seeds[i])
            with torch.inference_mode():
                y = self.model.generate(**x, do_sample=True, max_new_tokens=MAX_NEW_TOKENS,
                                        num_return_sequences=n, **SAMPLING)  # fmt: skip
            rows, ends = [], self.model.generation_config.eos_token_id
            for ids in y[:, x["input_ids"].shape[1] :].tolist():
                used = next((k for k, t in enumerate(ids) if t in ends), None)
                kept = ids if used is None else ids[:used]
                rows.append((self.tok.decode(kept, skip_special_tokens=True), len(kept),
                             "length" if used is None else "stop"))  # fmt: skip
            out += [rows[k : k + n] for k in range(0, len(rows), n)]
        return out


BACKENDS = {"vllm": VLLM, "hf": Transformers}


def generate(problems, out, n, backend, chunk=500):
    """backend(messages, n, seeds) returns n (text, tokens, finish reason) for every message."""
    out = Path(out)
    have = Counter(r["id"] for r in read_jsonl(out)) if out.exists() else Counter()
    # the seed belongs to the problem's place in the file, so resuming does not change it
    todo = [(p, SEED * 100_000 + i) for i, p in enumerate(problems) if have[p.id] < n]
    out.parent.mkdir(parents=True, exist_ok=True)
    tokens, start = 0, time.monotonic()
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        answers = backend([solve_message(p) for p, _ in part], n, [s for _, s in part])
        with open(out, "a") as f:
            for (p, _), samples in zip(part, answers, strict=True):
                rows = [{"id": p.id, "sample": k, "text": t, "tokens": c, "finish": why}
                        for k, (t, c, why) in enumerate(samples)]  # fmt: skip
                f.write("".join(json.dumps(r) + "\n" for r in rows))
                tokens += sum(r["tokens"] for r in rows)
        print(f"generated {i + len(part)}/{len(todo)} problems", flush=True)
    return {"problems": len(todo), "samples": n * len(todo), "tokens": tokens,
            "seconds": round(time.monotonic() - start, 1)}  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--backend", choices=BACKENDS, default="vllm")
    ap.add_argument("--stats", help="write speed figures to this file")
    args = ap.parse_args()
    start = time.monotonic()
    backend = BACKENDS[args.backend]()
    loading = round(time.monotonic() - start, 1)
    stats = generate(load(args.problems)[: args.limit], args.out, args.samples, backend, args.chunk)
    stats |= {"backend": args.backend, "loading seconds": loading, "sampling": SAMPLING, "revision": REVISION}
    print(json.dumps(stats))
    if args.stats:
        Path(args.stats).write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
