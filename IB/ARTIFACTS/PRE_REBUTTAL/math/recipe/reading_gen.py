"""
Math reading stage (2026-11-25, READING_STAGE.md): generate from reading_build.py's prompt files on one GPU with plain vLLM: the
question writer (arm gen) and the untuned 9B's short no-think answers (the KL targets and the dev panel's held targets).
Each prompt row: id, group (the run; rows of one run are adjacent, so they share the run's prefix in vLLM's prefix cache),
prompt_token_ids (9B chat template, enable_thinking False), max_tokens, seed. Sampling: Qwen's no-think recommendation (temperature
0.7, top-p 0.8, top-k 20, min-p 0), SamplingParams(seed=row seed + --seed-offset). --shard I/N takes the runs (groups) whose sha1 is I mod N.
Every finished request is appended to <out>/gen_<name>.<shard>.jsonl at once (id = prompt id + "#" + seed); a restart skips ids
already there (preemption resume).

    python reading_gen.py --prompts prompts_answer_fixed_canon_train.jsonl --out OUT --name fixed --shard 0/2 [--model M] [--seed-offset 0]
"""
import argparse
import hashlib
import json
import socket
import time
from pathlib import Path

SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
MODEL = "Qwen/Qwen3.5-9B"


def _ok(line: str) -> bool:
    try:
        json.loads(line)
        return True
    except ValueError:
        return False


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--ids-file", type=Path, default=None, help="JSON list of prompt ids to run (default: all)")
    p.add_argument("--seed-offset", type=int, default=0, help="a second round (e.g. the writer's retries): seed = row seed + offset")
    p.add_argument("--max-model-len", type=int, default=81_920)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n", type=int, default=1, help="samples per prompt (the writer: several candidates, the filter keeps the first good one); "
                   "with n > 1 candidate c is its own request (adjacent, so the prompt's prefill is cached) with seed row seed + offset + "
                   "1000 c and its own row: id + '.' + c, and 'cand'")
    a = p.parse_args()
    index, count = (int(x) for x in a.shard.split("/"))
    a.out.mkdir(parents=True, exist_ok=True)
    wanted = set(json.loads(a.ids_file.read_text())) if a.ids_file else None
    rows = []                                              # streamed: a shard keeps only its runs (group hash), in file order
    for line in open(a.prompts):
        if not line.strip():
            continue
        r = json.loads(line)
        if (wanted is None or r["id"] in wanted) and int(hashlib.sha1(r["group"].encode()).hexdigest(), 16) % count == index:
            rows.append(r)
    rows.sort(key=lambda r: (r["group"], r["id"]))
    rows = rows[:a.limit] if a.limit else rows
    path = a.out / f"gen_{a.name}.{index}of{count}.jsonl"
    done = set()
    if path.exists():
        with open(path) as f:
            good = [line for line in f if line.strip() and line.endswith("\n") and _ok(line)]
        path.write_text("".join(good))
        done = {json.loads(line)["id"] for line in good}
    rid_of = lambda r, c: f"{r['id']}#{r['seed'] + a.seed_offset}" + ("" if a.n == 1 else f".{c}")
    todo = [(r, c) for r in rows for c in range(a.n) if rid_of(r, c) not in done]
    print(f"reading_gen - {a.name} shard {a.shard}: {len(rows)} prompts x {a.n}, {len(todo)} to run, {len(done)} done before", flush=True)
    if not todo:
        return 0
    import vllm
    from vllm import LLM, SamplingParams
    clock = time.time()
    llm = LLM(model=a.model, max_model_len=a.max_model_len, kv_cache_dtype="auto", gpu_memory_utilization=a.gpu_memory_utilization,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)      # prefix caching: vLLM's default for the model
    load_seconds = time.time() - clock
    engine = llm.llm_engine
    meta = {"model": a.model, "vllm": vllm.__version__, "host": socket.gethostname(), "sampling": SAMPLING, "max_model_len": a.max_model_len,
            "engine_load_seconds": round(load_seconds, 1)}
    try:
        import torch
        meta["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    print(f"reading_gen - engine up in {load_seconds:.0f}s: {json.dumps(meta)}", flush=True)
    by_id, started, finished, prompt_tokens = {}, time.time(), 0, 0
    pending = list(todo)
    window = 2048                                          # requests in flight: enough for vLLM's batch, runs stay in prefix order
    with open(path, "a") as handle:
        while pending or engine.has_unfinished_requests():
            while pending and len(by_id) < window:
                r, cand = pending.pop(0)
                rid = rid_of(r, cand)
                max_tokens = min(int(r["max_tokens"]), a.max_model_len - len(r["prompt_token_ids"]))
                if max_tokens < 1:
                    handle.write(json.dumps({"id": rid, "prompt_id": r["id"], "finish": "too_long", "text": "", "token_ids": [],
                                             "generated_tokens": 0, "prompt_tokens": len(r["prompt_token_ids"])}) + "\n")
                    continue
                by_id[rid] = (r, max_tokens, cand)
                engine.add_request(rid, {"prompt_token_ids": r["prompt_token_ids"]},
                                   SamplingParams(**SAMPLING, max_tokens=max_tokens, seed=r["seed"] + a.seed_offset + 1000 * cand))
            for output in engine.step():
                if not output.finished:
                    continue
                r, max_tokens, cand = by_id.pop(output.request_id)
                prompt_tokens += len(r["prompt_token_ids"])
                for c in output.outputs[:1]:
                    handle.write(json.dumps({"id": output.request_id, "prompt_id": r["id"], **({} if a.n == 1 else {"cand": cand}), "name": a.name, "model": a.model, "seed": r["seed"] + a.seed_offset,
                                             "prompt_tokens": len(r["prompt_token_ids"]), "chat_text_sha256": r["chat_text_sha256"], "max_tokens": max_tokens,
                                             "generated_tokens": len(c.token_ids), "finish": str(c.finish_reason),
                                             "stop_reason": c.stop_reason if isinstance(c.stop_reason, (int, str, type(None))) else str(c.stop_reason),
                                             "text": c.text, "token_ids": list(c.token_ids), "seconds": round(time.time() - started, 1)},
                                            ensure_ascii=False) + "\n")
                handle.flush()
                finished += 1
                if finished % 500 == 0:
                    el = time.time() - started
                    print(f"reading_gen - {a.name}: {finished}/{len(todo)} in {el:.0f}s ({prompt_tokens / el:.0f} prompt tok/s)", flush=True)
    seconds = time.time() - started
    with open(a.out / "timing.jsonl", "a") as handle:
        handle.write(json.dumps({"name": a.name, "shard": a.shard, **meta, "requests": len(todo), "done_before": len(done), "prompt_tokens": prompt_tokens,
                                 "segment_seconds": round(seconds, 1), "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    print(f"reading_gen - {a.name}: {len(todo)} requests in {seconds:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
