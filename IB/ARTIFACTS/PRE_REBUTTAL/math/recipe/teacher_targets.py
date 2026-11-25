"""
Math reading stage (2026-11-25, READING_STAGE.md): precompute the KL teacher targets of a packet's training items, so the reading
stage can train data-parallel on 2 GPUs (the trainer's distributed path takes KL only from a precomputed teacher_targets_file;
ac_model_training.py __post_init__). The teacher is the frozen untuned 9B (the pair's reader adapter is asserted zero) reading the
item's teacher view (the full run + question), teacher-forced on the 9B's own answer: top-32 targets with the gold token included and
the gold log-probs, exactly the trainer's own _store_teacher_targets (the online teacher of a single-GPU run). The reader never trains
in this stage (reader LR 0), so the targets stay valid for the whole run.

    python teacher_targets.py --pair PAIR/ac PAIR/reader --items PACKET/items.pkl --out T_<i>of<n>.pt --shard i/n   (one GPU per shard)
    python teacher_targets.py --merge T_0of2.pt T_1of2.pt --items PACKET/items.pkl --out teacher.pt               (CPU; every item covered)
Shard i/n takes the items whose index (in the packet's train list) is i mod n. Resumable per shard (flushes every --save-every items).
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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, metavar=("AC", "READER"))
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--merge", type=Path, nargs="+")
    a = p.parse_args()
    import torch
    with open(a.items, "rb") as f:
        items = list(pickle.load(f)["train"])
    if a.merge:
        merged = {"top_k": None, "targets": {}, "target_logp": {}}
        for path in a.merge:
            d = torch.load(path, map_location="cpu", weights_only=False)
            if merged["top_k"] not in (None, d["top_k"]):
                raise SystemExit(f"{path}: top_k {d['top_k']} vs {merged['top_k']}")
            merged["top_k"] = d["top_k"]
            merged["targets"].update(d["targets"])
            merged["target_logp"].update(d["target_logp"])
        meta = json.loads(a.merge[0].with_suffix(".json").read_text())
        keys = set()
        for path in a.merge:
            keys |= set(json.loads(path.with_suffix(".json").read_text())["keys"])
        if len(keys) != len(items) or len(merged["targets"]) < len(set(keys)):
            raise SystemExit(f"merge covers {len(keys)} item keys / {len(merged['targets'])} entries of {len(items)} items")
        torch.save(merged, a.out)
        a.out.with_suffix(".json").write_text(json.dumps({"entries": len(merged["targets"]), "items": len(items), "top_k": merged["top_k"],
                                                          "reader_adapter_sha256": meta["reader_adapter_sha256"], "shards": [str(x) for x in a.merge]}))
        print(json.dumps({"merged": len(merged["targets"]), "items": len(items)}), flush=True)
        return 0

    import sec45_common as S
    S.setup_environment("res")
    S.require_cuda(torch)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from math_proxy_eval import adapter_hash
    from picker_score import reader_zero
    if not reader_zero(a.pair[1]):
        raise SystemExit(f"{a.pair[1]}: reader adapter is not zero (the reading stage's teacher is the untuned 9B)")
    from activation.ac_model import ActivationContextStudyGenerator, ActivationContextTrainer, ActivationContextTrainingConfig
    from activation.autotuners import configure_fla_runtime
    from run_qa import AC, harness
    started = time.monotonic()
    index, count = (int(x) for x in a.shard.split("/"))
    mine = [x for n, x in enumerate(items) if n % count == index]
    S.check_pair_mode(a.pair[0], a.pair[1], "res")
    h = harness(a.pair[0], a.pair[1], summary_layout=S.LAYOUT)
    ac = ActivationContextStudyGenerator(h, AC).ac_model
    config = ActivationContextTrainingConfig(loss_kind="kl", learning_rate_target_lora=0.0, teacher_cache_top_k=32, max_example_tokens=72000,
                                             micro_batch_examples=1, completion_samples=0, distributed=False)   # = sec45_train's KL settings
    trainer = ActivationContextTrainer(h, config)
    if a.out.exists():
        trainer.load_teacher_targets(a.out)
    examples = [trainer.build_example(ac, x) for x in mine]
    keys = [e.teacher_cache_key for e in examples]
    todo = [e for e in examples if e.teacher_cache_key not in trainer.teacher_cache]
    print(f"teacher_targets: shard {a.shard}: {len(mine)} items, {len(todo)} to compute", flush=True)
    meta = {"reader_adapter_sha256": adapter_hash(a.pair[1]), "pair": a.pair, "shard": a.shard, "items": len(mine), "top_k": 32, "keys": keys}
    torch.cuda.reset_peak_memory_stats()
    with configure_fla_runtime(trainer._autotuning_variables(ac)["fla_config"]):
        h.module_manager.ensure_lora(ac.config.target_model_lora_name)
        device = ac.prepare()
        for start in range(0, len(todo), a.save_every):
            block = todo[start:start + a.save_every]
            stats = trainer._store_teacher_targets(ac, block, device)
            trainer.save_teacher_targets(a.out)
            a.out.with_suffix(".json").write_text(json.dumps({**meta, "entries": len(trainer.teacher_cache)}))
            print(f"teacher_targets: {start + len(block)}/{len(todo)} ({time.monotonic() - started:.0f}s; coverage {stats['coverage']})", flush=True)
    trainer.save_teacher_targets(a.out)
    a.out.with_suffix(".json").write_text(json.dumps({**meta, "entries": len(trainer.teacher_cache)}))
    print(json.dumps({"done": True, "entries": len(trainer.teacher_cache), "items": len(mine), "wall_seconds": round(time.monotonic() - started, 1),
                      "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "device": torch.cuda.get_device_name(0)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
