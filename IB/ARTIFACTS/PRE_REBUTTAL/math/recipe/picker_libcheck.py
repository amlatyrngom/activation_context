"""
Math pickers (2026-11-23): the picker loss added to activation/ac_model/ac_model_training.py must leave every other item bit-identical.
Scores the first N items of an existing packet (SFT, deterministic, no gradient) with whichever `activation` package is first on
PYTHONPATH and prints each item's loss and gold NLL at full float precision. math_job.sh libcheck runs it once with the previous
bundle's library and once with the picker bundle's and compares the two outputs.

    python picker_libcheck.py --pair PAIR/ac PAIR/reader --packet PACKET_DIR --n 4 --out OUT.json
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

KIT = os.environ.get("SEC45_KIT")
if KIT:
    sys.path.insert(0, KIT)
import sec45_common as S  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, required=True)
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    S.setup_environment("res")
    import torch
    import activation
    from activation.ac_model import ActivationContextTrainer, ActivationContextTrainingConfig
    from run_qa import AC, harness
    h = harness(a.pair[0], a.pair[1], summary_layout=S.LAYOUT)
    with open(a.packet / "items.pkl", "rb") as f:
        items = pickle.load(f)["train"][:a.n]
    config = ActivationContextTrainingConfig(loss_kind="sft", learning_rate_target_lora=0.0, max_example_tokens=72000, micro_batch_examples=1,
                                             completion_samples=0, deterministic=True, distributed=False)
    summary = ActivationContextTrainer(h, config).eval(AC, items)
    out = {"library": str(Path(activation.__file__).resolve().parent), "items": [
        {"item_id": r["item_id"], "loss": repr(r["loss"]), "gold_nll": repr(r["gold_nll"]), "tokens": len(r["target_logp"])} for r in summary["per_item"]],
        "device": torch.cuda.get_device_name(0)}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
