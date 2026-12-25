"""The whole path on a CPU with a scripted stand-in for the model."""

from honellm.generate import generate
from honellm.problems import dump, load, load_invented, read_jsonl
from honellm.verify import verify


def test_generate_and_verify(tmp_path):
    problems = load_invented()[:4]
    dump(tmp_path / "p.jsonl", problems)
    problems = load(tmp_path / "p.jsonl")
    calls = []

    def model(chats, n, seeds):
        calls.append(seeds)
        out = []
        for chat in chats:
            p = next(p for p in problems if p.text in chat[0]["content"])
            out.append([(f"```python\n{p.solution}\n```", 10, "stop"), ("no idea", 2, "stop")][:n])
        return out

    out = tmp_path / "s.jsonl"
    generate(problems[:2], out, 2, model, chunk=1)
    stats = generate(problems, out, 2, model, chunk=1)
    assert stats["problems"] == 2 and len(calls) == 4  # the first two are not asked again
    assert len({s for c in calls for s in c}) == 4

    samples = read_jsonl(out)
    first = verify(problems, samples, tmp_path / "v.jsonl")
    assert (first["samples"], first["passed"], first["problems with a verified answer"]) == (8, 4, 4)
    assert first["solved by every sample"] == 0
    before = (tmp_path / "v.jsonl").read_text()
    assert verify(problems, samples, tmp_path / "v.jsonl") == first
    assert (tmp_path / "v.jsonl").read_text() == before
