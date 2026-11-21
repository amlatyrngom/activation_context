"""
Math recipe (2026-11-17): the dev evaluation inputs on CPU (this host), so the GPU eval (math_eval.py) needs no host-only code.
Per dev problem: the prompt texts around the three runs (texts[0] + run 1 + texts[1] + run 2 + texts[2] + run 3 + texts[3] = the
full-runs prompt, asserted), the runs, the results, the gold task, k, and the 9B chat-template token ids of the "full" and "results"
prompts (from build_data.py's prompts_dev.jsonl: the eval asserts that the harness builds exactly these ids for the text arms).

    .venv/bin/python -I make_eval_inputs.py [SPLIT]     -> IB/TMP/PRE_REBUTTAL/math_recipe/data/eval_inputs_<split>.jsonl (+ .sha256)
    .venv/bin/python -I make_eval_inputs.py SPLIT --joint   -> data/eval_inputs_<split>_joint.jsonl: + per problem "joint" (arm J,
        2026-11-20): build_packets.joint_groups / joint_texts at r 0.1 (the training layout, split over 40,960 encoder tokens at a run
        boundary), the parts' encoder tokens and rows (the pair's part_view_rows; math_eval.py arm ac_r10j asserts them)
    .venv/bin/python -I make_eval_inputs.py train --min-difficulty 8.5   -> data/eval_inputs_train_ge8.5.jsonl (arm P, 2026-11-20: the
        on-policy samples of the AC r10 recipe student on the training problems at >= 8.5; the full-runs prompt only)
    .venv/bin/python -I make_eval_inputs.py train --k 0,1 --results-prompt   -> data/eval_inputs_train_k01_res.jsonl (arm R,
        2026-11-21: the results-only reader's re-solves on the training problems with k in {0,1}): + the "results" prompt, built as
        build_data.py builds it for dev (run_synth1call_v2.build_prompt on the task's agent_prompt; asserted equal to prompts_dev.jsonl
        on all 200 dev problems before use), chat text and token ids with the 9B tokenizer
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_packets as B  # noqa: E402  (sets up the paths of the host kits)


def main() -> int:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    joint = "--joint" in sys.argv[2:]
    floor = float(sys.argv[sys.argv.index("--min-difficulty") + 1]) if "--min-difficulty" in sys.argv else None
    ks = [int(x) for x in sys.argv[sys.argv.index("--k") + 1].split(",")] if "--k" in sys.argv else None
    with_results = "--results-prompt" in sys.argv[2:]
    problems = B.load_problems(split)
    if floor is not None:
        problems = {t: p for t, p in problems.items() if float(p["difficulty"]) >= floor}
    if ks is not None:
        problems = {t: p for t, p in problems.items() if p["k"] in ks}
    if joint:
        h, study = B.setup()
        ac = study.ac_model
        side = lambda text: ac.side_token_count([{"role": "user", "content": text}], [], None)
    prompts = {}
    for r in map(json.loads, open(B.DATA / f"prompts_{split}.jsonl")):
        prompts.setdefault(r["task_id"], {})[r["condition"]] = {"text": r["prompt"], "ids": r["prompt_token_ids"]}
    if with_results:
        import build_data as BD
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BD.HF9)
        build = lambda p: BD.results_prompt("deepmath", p["dataset_task"]["agent_prompt"], "synth_result", p["solver_results"], [None] * 3)
        dev = B.load_problems("dev")
        for r in map(json.loads, open(B.DATA / "prompts_dev.jsonl")):
            if r["condition"] == "results":
                assert build(dev[r["task_id"]]) == r["prompt"], r["task_id"]
        for task_id in problems:
            if "results" not in prompts[task_id]:
                text = build(problems[task_id])
                chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
                prompts[task_id]["results"] = {"text": text, "ids": tok.encode(chat, add_special_tokens=False)}
    out = B.DATA / (f"eval_inputs_{split}" + (f"_ge{floor:g}" if floor is not None else "") + (f"_k{''.join(map(str, ks))}" if ks is not None else "")
                    + ("_res" if with_results else "") + ("_joint" if joint else "") + ".jsonl")
    parts_count, clamped = {}, 0
    with open(out, "w") as f:
        for task_id in sorted(problems):
            p = problems[task_id]
            full, content = B.synth_views(p, "AC", 0.1)
            texts = [piece["text"] for piece in content if piece.get("type") == "text"]
            assert len(texts) == 4 and full == prompts[task_id]["full"]["text"]
            assert texts[0] + p["runs"][0] + texts[1] + p["runs"][1] + texts[2] + p["runs"][2] + texts[3] == full
            row = {"task_id": task_id, "k": p["k"], "difficulty": p["difficulty"], "dataset_task": p["dataset_task"],
                   "solver_results": p["solver_results"], "solver_right": p["solver_right"], "texts": texts, "runs": p["runs"],
                   "prompts": {c: {"text": v["text"], "ids": v["ids"]} for c, v in prompts[task_id].items()}}
            if joint:
                groups = B.joint_groups(p, side)
                jt, parts = B.joint_texts(p, groups)
                tokens = [side(x) for x in parts]
                rows = [ac.part_view_rows([{"role": "user", "content": x}], 0.1, None) for x in parts]
                clamped += sum(r != -(-n // 10) for r, n in zip(rows, tokens))
                parts_count[task_id] = len(parts)
                row["joint"] = {"limit": B.JOINT_LIMIT, "groups": groups, "texts": jt, "parts": parts, "side_tokens": tokens, "rows": rows}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out.parent / (out.name + ".sha256")).write_text(hashlib.sha256(out.read_bytes()).hexdigest() + f"  {out.name}\n")
    print(f"{len(problems)} problems -> {out}")
    if joint:
        from collections import Counter
        print(json.dumps({"split": split, "parts_per_problem": dict(Counter(parts_count.values())), "multi_part": sorted(t for t, n in parts_count.items() if n > 1),
                          "parts_not_ceil_0.1": clamped}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
