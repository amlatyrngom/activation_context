"""
Math pickers (2026-11-25, coordinator's apples-to-apples speed pass, dev only): wall clock of one pick, one request at a time, on the
speed pass's seeded 30 dev problems (data/speed_dev.json, the same 30 the synthesis arms were timed on). One pick = the encoder pass
over the problem's 3 runs (one encode_batch call) + one reader forward that reads the label log-probs of "1" / "2" / "3": the same
trainer.eval path picker_score.py scores with (HF, batch size 1; the vLLM residual path serves generation, not this teacher-forced
label read). Per request: torch.cuda.synchronize() before and after, so the seconds are end to end (item -> example build -> encode
-> reader forward -> log-probs on the host); the encoder share is the wrapped encode_batch call, synchronized the same way.
Model load and --warmup picks (dev problems outside the 30) are not timed, as the synthesis pass did not time engine start.

Passes: each --passes entry is a kernel setting, "det" (deterministic kernels, the setting every scored pick used) and/or "nodet";
every pass times all --perms orderings of the 30 problems (p012 first: the headline is p012 = one pick per problem, 30 requests).

    python picker_speed.py --pair PAIR/ac PAIR/reader --items ac_canon_dev.pkl --speed speed_dev.json --out speed.jsonl
"""
import argparse
import json
import os
import pickle
import socket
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
    p.add_argument("--items", required=True)
    p.add_argument("--speed", required=True, help="speed_dev.json (tasks)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--perms", default="p012,p021,p102,p120,p201,p210")
    p.add_argument("--passes", default="det,nodet")
    p.add_argument("--warmup", type=int, default=3)
    a = p.parse_args()
    started = time.monotonic()
    S.setup_environment("res")
    import torch
    S.require_cuda(torch)
    from activation.ac_model import ActivationContextTrainer, ActivationContextTrainingConfig
    from run_qa import AC, harness
    S.check_pair_mode(a.pair[0], a.pair[1], "res")
    speed = json.load(open(a.speed))
    tasks = list(speed["tasks"])
    with open(a.items, "rb") as f:
        items = list(pickle.load(f)["items"])
    perms = a.perms.split(",")
    by_key = {(i.info["task_id"], i.info["perm"]): i for i in items}
    missing = [(t, q) for t in tasks for q in perms if (t, q) not in by_key]
    if missing:
        raise SystemExit(f"{len(missing)} speed items missing, e.g. {missing[:3]}")
    warm = [i for i in items if i.info["task_id"] not in set(tasks) and i.info["perm"] == perms[0]][:a.warmup]
    h = harness(a.pair[0], a.pair[1], summary_layout=S.LAYOUT)
    config = ActivationContextTrainingConfig(loss_kind="sft", learning_rate_target_lora=0.0, max_example_tokens=72000, micro_batch_examples=1,
                                             completion_samples=0, deterministic=True, distributed=False)
    trainer = ActivationContextTrainer(h, config)
    ac_model = h.module_manager.get_ac_model(AC)
    inner = ac_model.encode_batch
    clock = {"seconds": 0.0, "calls": 0, "parts": 0}

    def timed_encode(requests, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = inner(requests, **kw)
        torch.cuda.synchronize()
        clock["seconds"] += time.perf_counter() - t0
        clock["calls"] += 1
        clock["parts"] += len(requests)
        return out
    ac_model.encode_batch = timed_encode
    load_seconds = time.monotonic() - started
    device = torch.cuda.get_device_name(0)
    print(f"picker_speed: {len(tasks)} problems x {len(perms)} orderings, passes {a.passes}, warmup {len(warm)}; device {device}; "
          f"load {load_seconds:.1f}s", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for kernel in a.passes.split(","):
            trainer.config.deterministic = kernel == "det"
            for item in warm:
                trainer.eval(AC, [item], release=False, reporting_name="speed_warmup")
            for perm in perms:
                for task in tasks:
                    item = by_key[(task, perm)]
                    clock.update(seconds=0.0, calls=0, parts=0)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    row = trainer.eval(AC, [item], release=False, reporting_name="speed")["per_item"][0]
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - t0
                    info = item.info
                    logp = row["target_logp"]
                    f.write(json.dumps({"task_id": task, "perm": perm, "kernels": kernel, "seconds": round(wall, 4),
                                        "encoder_seconds": round(clock["seconds"], 4), "encode_calls": clock["calls"], "encoded_runs": clock["parts"],
                                        "student_tokens": row["student_tokens"], "side_tokens": info.get("side_tokens"), "rows": info.get("rows"),
                                        "k": info["k"], "label_correct": info["label_correct"], "logp": logp}) + "\n")
                    f.flush()
                print(f"picker_speed: {kernel} {perm} done, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    print(json.dumps({"done": True, "device": device, "host": socket.gethostname(), "load_seconds": round(load_seconds, 1),
                      "wall_seconds": round(time.monotonic() - started, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                      "torch": torch.__version__}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
