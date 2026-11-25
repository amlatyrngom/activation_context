"""
Math answer-fidelity probe A (2026-11-25, READING_STAGE.md): "What is this run's final answer?" from one run alone (reading_build.py
probe items: the picker's encoder view of the run, or its full text; no problem statement). Frozen reader (the pair's reader adapter
is asserted zero: the untuned 9B), HF forward, GREEDY decode of at most --max-new tokens, no thinking (the trainer's batched decode,
ActivationContextTrainer._sample_completions_batched, as sec45_eval.py). The replies are scored on the host (reading_report.py: exact
match with math_equal, the recipe's answer-equivalence check, against the run's actual final answer). Resumable (ids in OUT skipped).

    python probe_gen.py --pair PAIR/ac PAIR/reader --items probeA_ac_dev.pkl --out OUT.jsonl [--batch 8] [--max-new 64]
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

KIT = os.environ.get("SEC45_KIT")
if KIT:
    sys.path.insert(0, KIT)
import sec45_common as S  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, required=True, metavar=("AC", "READER"))
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    started = time.monotonic()
    S.setup_environment("res")
    import torch
    S.require_cuda(torch)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from picker_score import reader_zero
    if not reader_zero(a.pair[1]):
        raise SystemExit(f"{a.pair[1]}: reader adapter is not zero (the probe reads with the untuned reader)")
    from activation.ac_model import ActivationContextStudyGenerator, ActivationContextTrainer, ActivationContextTrainingConfig
    from activation.ac_model.ac_model_training import ActivationContextTrainingProgress
    from activation.autotuners import configure_fla_runtime
    from run_qa import AC, harness
    S.check_pair_mode(a.pair[0], a.pair[1], "res")
    h = harness(a.pair[0], a.pair[1], summary_layout=S.LAYOUT)
    study = ActivationContextStudyGenerator(h, AC)
    ac = study.ac_model
    with open(a.items, "rb") as f:
        items = list(pickle.load(f)["items"])
    items = items[:a.limit] if a.limit else items
    done = set()
    if a.out.exists():
        for line in open(a.out):
            try:
                done.add(json.loads(line)["item_id"])
            except ValueError:
                pass
    todo = [i for i in items if i.item_id not in done]
    print(f"probe_gen: {len(items)} items, {len(done)} done, {len(todo)} to decode (greedy, batch {a.batch}, max_new {a.max_new})", flush=True)
    trainer = ActivationContextTrainer(h, ActivationContextTrainingConfig(loss_kind="sft", distributed=False, completion_sampling=None,
                                                                          completion_max_new_tokens=a.max_new, max_example_tokens=72000))
    tokenizer = ac.target.tokenizer
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def on_batch(indexes, samples):
        with open(a.out, "a") as f:
            for index, sample in zip(indexes, samples):
                item = todo[index]
                text = sample["student"] if isinstance(sample, dict) else sample.student
                pred = text.strip()
                f.write(json.dumps({"item_id": item.item_id, "task_id": item.info["task_id"], "seed": item.info["seed"], "k": item.info["k"],
                                    "difficulty": item.info["difficulty"], "solver_right": item.info["right"], "answer": item.info["answer"],
                                    "pred": pred, "new_tokens": len(tokenizer.encode(text, add_special_tokens=False))}) + "\n")
        print(f"probe_gen: batch done ({time.monotonic() - started:.0f}s)", flush=True)

    stats = {}
    torch.cuda.reset_peak_memory_stats()
    if todo:
        progress = ActivationContextTrainingProgress(1, 1, 1, 0, 1, 0, 0., 0.)
        with configure_fla_runtime(trainer._autotuning_variables(ac)["fla_config"]):
            ac.prepare()
            h.module_manager.ensure_lora(ac.config.target_model_lora_name)
            for parameter in h.module_manager.lora_parameters(ac.config.target_model_lora_name):
                parameter.data = parameter.data.to(torch.bfloat16 if torch.cuda.is_available() else parameter.dtype)
            trainer._sample_completions_batched(ac, todo, progress, batch_size=a.batch, on_batch=on_batch, stats=stats)
    rows = [json.loads(line) for line in open(a.out)]
    print(json.dumps({"done": True, "items": len(rows), "decode": stats,
                      "wall_seconds": round(time.monotonic() - started, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                      "device": torch.cuda.get_device_name(0), "reader_zero": True}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
