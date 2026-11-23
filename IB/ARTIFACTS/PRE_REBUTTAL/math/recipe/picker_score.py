"""
Math pickers (2026-11-23): score picker items (picker_build.py) with a pair, teacher-forced, no sampling. Per item, the full-vocab
log-probs of the labels "1" / "2" / "3" at the label slot after "Correct agent: " (ac_model_training._label_loss through the trainer's
own eval: the same HF forward as training, the pair's reader adapter applied). Text items have no AC parts: the reader alone
(a frozen pair's reader adapter is zero, so that is the untuned 9B; asserted with --expect-zero-reader). Resumable: items already
in OUT are skipped; results are appended per chunk.

    python picker_score.py --pair PAIR/ac PAIR/reader --items A.pkl[,B.pkl] --out OUT.jsonl [--chunk 48] [--expect-zero-reader]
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


def reader_zero(path: str) -> bool:
    from safetensors import safe_open
    with safe_open(str(Path(path) / "adapter_model.safetensors"), "pt") as f:
        return all(float(f.get_tensor(k).abs().max()) == 0.0 for k in f.keys() if "lora_B" in k)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, required=True, metavar=("AC", "READER"))
    p.add_argument("--items", required=True, help="comma-separated picker pickles")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=48)
    p.add_argument("--limit", type=int, default=0, help="first N items only (a smoke)")
    p.add_argument("--expect-zero-reader", action="store_true")
    p.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()
    started = time.monotonic()
    S.setup_environment("res")
    import torch
    S.require_cuda(torch)
    zero = reader_zero(a.pair[1])
    if a.expect_zero_reader and not zero:
        raise SystemExit(f"{a.pair[1]}: reader adapter is not zero (this arm is the untuned reader)")
    from activation.ac_model import ActivationContextTrainer, ActivationContextTrainingConfig
    from run_qa import AC, harness
    S.check_pair_mode(a.pair[0], a.pair[1], "res")
    h = harness(a.pair[0], a.pair[1], summary_layout=S.LAYOUT)   # the 2B / 4B pairs (a 9B encoder = reader pair would need math_eval.eval_harness)
    items = []
    for path in a.items.split(","):
        with open(path, "rb") as f:
            items += list(pickle.load(f)["items"])
    if a.limit:
        items = items[:a.limit]
    done = set()
    if a.out.exists():
        for line in open(a.out):
            try:
                done.add(json.loads(line)["item_id"])
            except ValueError:
                pass
    todo = [i for i in items if i.item_id not in done]
    print(f"picker_score: {len(items)} items, {len(done)} done, {len(todo)} to score; reader zero {zero}", flush=True)
    config = ActivationContextTrainingConfig(loss_kind="sft", learning_rate_target_lora=0.0, max_example_tokens=72000, micro_batch_examples=1,
                                             completion_samples=0, deterministic=a.deterministic, distributed=False)
    trainer = ActivationContextTrainer(h, config)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    by_id = {i.item_id: i for i in todo}
    for start in range(0, len(todo), a.chunk):
        chunk = todo[start:start + a.chunk]
        t0 = time.monotonic()
        summary = trainer.eval(AC, chunk, release=False, reporting_name="picker")
        with open(a.out, "a") as f:
            for row in summary["per_item"]:
                info = by_id[row["item_id"]].info
                f.write(json.dumps({"item_id": row["item_id"], "task_id": info["task_id"], "eval_split": info["eval_split"], "perm": info["perm"],
                                    "k": info["k"], "solver_right": info["solver_right"], "label_correct": info["label_correct"],
                                    "label_choices": info["label_choices"], "logp": row["target_logp"], "student_tokens": row["student_tokens"],
                                    "loss": row["loss"]}) + "\n")
        print(f"picker_score: {start + len(chunk)}/{len(todo)} in {time.monotonic() - t0:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    print(json.dumps({"done": True, "items": len(items), "scored_now": len(todo), "wall_seconds": round(time.monotonic() - started, 1),
                      "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "device": torch.cuda.get_device_name(0),
                      "reader_zero": zero}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
