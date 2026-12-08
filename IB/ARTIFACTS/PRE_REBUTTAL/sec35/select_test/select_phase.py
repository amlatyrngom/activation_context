"""Select -> text baseline, selector step (2026-12-08, held-out rerun of the paper's `sel{K}r` arm for §3.1).

Faithful port of phase_select in the original rq_select_eval2.py (S3 rq_runs/20261027_select_baseline/, run_select2.sh `--tag r`),
changed only where the data format changed: the ranking is the row's plain BM25 top200[:k] (hotpot_tasks_bm25e_v1, no gold
injection) instead of load_top(eval500). Everything else is the original's:
  - calls of 20 passages in BM25 order (k/20 calls), numbered by global rank (passages_block(corpus, idx, start));
  - prompt SELECT (verbatim), chat template, thinking off; the untuned Qwen3.5-2B, vLLM, GREEDY (temperature 0), at most 64 new tokens;
  - parse_selected (verbatim): numbers in the last "Selected:" line (else anywhere) inside the call, de-duplicated, the first 2 kept
    (--max-select 2 of 20 = the AC ratio 1/10).
Writes OUT_DIR/<split>.sel<k>r.select.jsonl: {"id", "calls": [{start, prompt_tokens, new_tokens, length_stop, text, selected}]},
selected = corpus indexes in the order named. A finished file is skipped.

  python select_phase.py --data HOTPOT_DIR --split test1000 --ks 100 200 --out-dir OUT [--limit 50]   (needs rq_common on PYTHONPATH)
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import rq_common as C

SELECTOR_ID = "Qwen/Qwen3.5-2B"
SELECT = ("Below are passages retrieved by a search engine for a question; most are irrelevant. Which passages contain information "
          "needed to answer the question? Name at most {m} passages, the most relevant first. Reply with one line of the form\n"
          "Selected: <passage numbers, most relevant first, comma-separated>\nor, if no passage is relevant,\nSelected: none\n\n"
          "Question: {question}\n\n{passages}")


def calls_of(ranking, per_call):
    return [(c * per_call + 1, [int(x) for x in ranking[c * per_call:(c + 1) * per_call]]) for c in range((len(ranking) + per_call - 1) // per_call)]


def parse_selected(text: str, start: int, n: int, m: int) -> list[int]:
    """1-based global passage numbers named in the reply's last 'Selected:' line (else anywhere), inside the call, at most m, in order."""
    lines = [l for l in text.splitlines() if l.strip().lower().lstrip("*").startswith("selected")]
    src = lines[-1] if lines else text
    out = []
    for x in re.findall(r"\d+", src):
        v = int(x)
        if start <= v < start + n and v not in out:
            out.append(v)
    return out[:m]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True); p.add_argument("--split", required=True); p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ks", type=int, nargs="+", default=[100, 200]); p.add_argument("--limit", type=int)
    p.add_argument("--per-call", type=int, default=20); p.add_argument("--max-select", type=int, default=2)
    p.add_argument("--select-tokens", type=int, default=64)
    a = p.parse_args()
    assert not C.THINK, "RQ_THINKING=0"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(a.data / f"{a.split}.jsonl")]
    rows = rows[:a.limit] if a.limit else rows
    todo = [k for k in a.ks if not (a.out_dir / f"{a.split}.sel{k}r.select.jsonl").exists()]
    if not todo:
        print("select_phase: nothing to do", flush=True)
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    corpus = C.load_corpus(a.data)
    tok = AutoTokenizer.from_pretrained(SELECTOR_ID)
    llm = LLM(model=SELECTOR_ID, max_model_len=16384, kv_cache_dtype="auto", gpu_memory_utilization=0.9, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    for k in todo:
        out = a.out_dir / f"{a.split}.sel{k}r.select.jsonl"
        t = time.time()
        prompts, jobs = [], []
        for r in rows:
            ranking = [int(x) for x in r["top200"][:k]]
            assert len(ranking) == k, (r["id"], len(ranking))
            for start, idx in calls_of(ranking, a.per_call):
                block = C.passages_block(corpus, idx, start).rstrip("\n")
                text = SELECT.format(m=a.max_select, question=r["question"], passages=block)
                ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                                         enable_thinking=False), add_special_tokens=False)
                prompts.append({"prompt_token_ids": ids})
                jobs.append((r["id"], start, idx, len(ids)))
        results = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=a.select_tokens))
        calls = {}
        for (qid, start, idx, n), res in zip(jobs, results):
            o = res.outputs[0]
            calls.setdefault(qid, []).append({"start": start, "prompt_tokens": n, "new_tokens": len(o.token_ids), "length_stop": o.finish_reason == "length",
                                              "text": o.text, "selected": [idx[v - start] for v in parse_selected(o.text, start, len(idx), a.max_select)]})
        with open(str(out) + ".tmp", "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "calls": calls[r["id"]]}) + "\n")
        os.rename(str(out) + ".tmp", out)
        print(f"select_phase {a.split} sel{k}r: {len(rows)} questions, {len(prompts)} calls in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
