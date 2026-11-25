"""
Math pickers (2026-11-23, user spec via the coordinator; a separate study, outside the frozen-reader recipe): the reader reads the
three runs and names the agent whose final answer is right. Host step on CPU: picker items for every input arm, split and ordering.

PROMPT  each arm's existing synthesis prompt, built by its own builder on the problem with its runs, results and solver_right
        permuted (agents renumbered by position), with only the instruction sentence and the final rule swapped for PICKER:
          full  build_packets.synth_views -> the 9B full-runs prompt (text)               (= arm "9B full runs")
          res   build_data.results_prompt                                                 (= arm "results-only")
          ac    synth_views' student content: each run its own AC part at r 0.1          (= ac_r10)
          ac5   the same as ac at r 0.2 (2026-11-25 capacity check; teacher view, problems, orderings and the 72k guard unchanged)
          acj   joint_views: the arm-J joint parts at r 0.1                              (= ac_r10j)
        INSTRUCTION's last sentence ("No tools are available to you: ... single best answer.") is dropped and FINAL_RULE replaced
        by PICKER; each swap is asserted to happen exactly once per prompt.
ANSWER  the Qwen3.5 template with enable_thinking=False (an empty thinking block), then the forced prefix "Correct agent: " and one
        label token "1" / "2" / "3" (single tokens, asserted). Items carry info label_choices (the 3 label ids) and label_correct
        (the ids of the positions whose run is right, solver_right); the trainer's picker loss (ac_model_training._label_loss) is
        -log sum p(correct labels) at the label slot, and its eval returns the full-vocab log-probs of the 3 labels.
ORDERS  all 6 permutations of the runs, "p012" ... "p210" (position i holds original run perm[i]).
SPLITS  train: the 343 training problems with k in {1, 2}; dev: 200; dh400: dev_hard v1 at difficulty >= 9 (100) + v2 (300).
        train2 (hill-climb b, 2026-11-23): the fresh picker-training draws tqa_math_pick_train_v1a / v1b with k in {1, 2}; packet
        m_pick_<arm>_v2 = v1's packet items (read back) + these (run with --splits train2; build_<arm>_v2.json).
        canon_dev / canon_train / canon_test (2026-11-24, CANONICAL_SPLIT.md): the frozen data/canonical_<split>.json; dev / test = its
        eval list (every k), train = its problems with k in {1, 2} -> packet m_pick_<arm>_canon (build_<arm>_canon_<splits>.json).
ABLATE  (2026-11-25, coordinator's dev diagnosis "does the picker use the run content?"; --ablate, dev only, Mixed problems k in
        {1, 2}; written as <arm>_<split>_<ablation>.pkl, never over the unablated file): the final-answer lines (solver_results) and
        the labels (solver_right) stay each agent's real ones; only the runs change, before the 6 orderings are made:
          xprob  "runs from another problem": problem t gets the 3 runs of problem sigma(t), each at its own position; sigma = a
                 derangement of the sorted Mixed problems, random.Random(0) shuffles until no fixed point
          swap   "runs swapped between agents": agent i gets the run of agent (i + 1) mod 3 of the same problem
        info["ablation"], info["run_source"] (task_id and original agent of the run each original agent now shows) are added.
Every item goes through the trainer's own builder (build_packets.build_all: limits, the 72k guard, AC rows); failures are reported.

    .venv/bin/python -I IB/ARTIFACTS/PRE_REBUTTAL/math/recipe/picker_build.py --arms full,res,ac,acj --splits train,dev,dh400 [--limit N]
Outputs: data/picker_v1/<arm>_<split>.pkl {"items": [...]} (eval items) and packets/m_pick_<arm>_v1/ (train: items.pkl, prepared.json,
build.json) under IB/TMP/PRE_REBUTTAL/math_recipe; picker_v1/build_<arm>.json (counts, drops, token stats).
"""
import argparse
import hashlib
import itertools
import json
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_packets as B  # noqa: E402  (sets the kit paths)
import build_data as BD  # noqa: E402
from build_prompts import INSTRUCTION_FULL  # noqa: E402
from run_synth1call_v2 import FINAL_RULE  # noqa: E402

PICKER = ("Exactly one of these final answers may be correct, or several may agree. Which agent's final answer is correct? "
          "Reply with the agent number only.")
PREFIX = "Correct agent: "
DROP = {"full": " No tools are available to you: reason about the task, their runs and their answers, then give the single best answer.",
        "res": " No tools are available to you: reason about the task and their answers, then give the single best answer."}
PERMS = list(itertools.permutations(range(3)))
RATIO = {"ac": 0.1, "acj": 0.1, "ac5": 0.2}          # encoder compression target of the compressed arms
OUT = B.DATA / "picker_v1"


def permuted(problem: dict, perm: tuple) -> dict:
    p = deepcopy(problem)
    for key in ("runs", "solver_results", "solver_right"):
        p[key] = [problem[key][i] for i in perm]
    return p


def swap(text: str, drop: str, counts: dict) -> str:
    """The picker's instruction swap on one text piece; counts how often each swap happened."""
    for old, new, key in ((drop, "", "drop"), (FINAL_RULE["deepmath"], PICKER, "rule")):
        n = text.count(old)
        counts[key] += n
        text = text.replace(old, new)
    return text


def views(problem: dict, arm: str, ac_name: str, joint_of) -> tuple[str, object]:
    """(the full-text picker prompt (teacher view), the arm's student content) for one ordering of one problem."""
    full, content = B.synth_views(problem, ac_name, RATIO.get(arm, 0.1))
    if arm == "acj":
        full2, content = B.joint_views(problem, ac_name, 0.1, joint_of(problem))
        assert full2 == full
    counts = {"drop": 0, "rule": 0}
    teacher = swap(full, DROP["full"], counts)
    assert counts == {"drop": 1, "rule": 1}, (problem["task_id"], counts)
    if arm == "full":
        return teacher, teacher
    if arm == "res":
        counts = {"drop": 0, "rule": 0}
        text = swap(BD.results_prompt("deepmath", problem["dataset_task"]["agent_prompt"], "synth_result", problem["solver_results"], [None] * 3),
                    DROP["res"], counts)
        assert counts == {"drop": 1, "rule": 1}, (problem["task_id"], counts)
        return teacher, text
    counts = {"drop": 0, "rule": 0}
    out = []
    for piece in content:
        out.append({**piece, "text": swap(piece["text"], DROP["full"], counts)} if piece.get("type") == "text" else piece)
    assert counts == {"drop": 1, "rule": 1}, (problem["task_id"], counts)
    return teacher, out


def item(problem: dict, perm: tuple, arm: str, split: str, ac_name: str, tok, labels: list, joint_of):
    from activation.ac_model import ActivationContextTrainingItem
    p = permuted(problem, perm)
    teacher, student = views(p, arm, ac_name, joint_of)
    correct = [labels[i] for i, right in enumerate(p["solver_right"]) if right]
    prefix = tok.encode(PREFIX, add_special_tokens=False)
    target = prefix + [correct[0] if correct else labels[0]]
    output = {"role": "assistant", "content": PREFIX + tok.decode([target[-1]])}
    order = "p" + "".join(map(str, perm))
    return ActivationContextTrainingItem(
        item_id=f"pk/{arm}/{split}/{problem['task_id']}/{order}", kind="picker",
        in_context_messages=[{"role": "user", "content": teacher}, deepcopy(output)],
        ac_messages=[{"role": "user", "content": student}, deepcopy(output)], in_context_start=1, ac_start=1,
        assistant_token_ids=[target], tools=None, weight=1.0, dataset_id="deepmath_picker", doc_ids=[problem["task_id"]],
        info={"family": "math_picker", "source": "math_picker", "panel_group": f"pick/{arm}", "chat_template_kwargs": {"enable_thinking": False},
              "task_id": problem["task_id"], "split": problem.get("split", split), "eval_split": split, "k": problem["k"],
              "difficulty": problem["difficulty"], "perm": order, "solver_right": p["solver_right"], "label_choices": labels,
              "label_correct": correct, "r": RATIO.get(arm, 0.1), "ratio": RATIO.get(arm), "arm": arm,
              "full_prompt_sha256": hashlib.sha256(teacher.encode()).hexdigest(),
              **({"ablation": problem["ablation"], "run_source": [problem["run_source"][i] for i in perm]} if "ablation" in problem else {})})


def ablated(problems: dict, how: str) -> dict:
    """The --ablate variants (see ABLATE above): only "runs" changes; answers and labels stay with their agents."""
    import random
    ids = sorted(t for t, p in problems.items() if p["k"] in (1, 2))
    if how == "xprob":
        rng, sigma = random.Random(0), list(ids)
        while any(a == b for a, b in zip(ids, sigma)):
            rng.shuffle(sigma)
        src = {t: [(o, j) for j in range(3)] for t, o in zip(ids, sigma)}
    elif how == "swap":
        src = {t: [(t, (j + 1) % 3) for j in range(3)] for t in ids}
    else:
        raise SystemExit(f"unknown ablation {how}")
    out = {}
    for t in ids:
        p = deepcopy(problems[t])
        p["runs"] = [problems[o]["runs"][j] for o, j in src[t]]
        p["ablation"], p["run_source"] = how, src[t]
        out[t] = p
    return out


def split_problems(split: str) -> dict:
    if split == "train":
        return {t: p for t, p in B.load_problems("train").items() if p["k"] in (1, 2)}
    if split == "train2":            # hill-climb b (2026-11-23): the fresh picker-training draws, k in {1, 2}
        a, b = B.load_problems("devhard_pick_a"), B.load_problems("devhard_pick_b")
        held = set(B.load_problems("train")) | set(B.load_problems("dev")) | set(B.load_problems("devhard")) | set(B.load_problems("devhard_v2"))
        assert not set(a) & set(b) and not (set(a) | set(b)) & held
        return {t: p for t, p in {**a, **b}.items() if p["k"] in (1, 2)}
    if split == "dev":
        return B.load_problems("dev")
    if split.startswith("canon_"):   # canonical split (2026-11-24, CANONICAL_SPLIT.md): data/canonical_<dev|train|test>.json, frozen
        which = split[len("canon_"):]
        doc = json.loads((B.DATA / f"canonical_{which}.json").read_text())
        every = {}
        for path in sorted(B.DATA.glob("problems_*.jsonl")):
            for r in map(json.loads, open(path)):
                assert every.setdefault(r["task_id"], r)["k"] == r["k"]
        ids = doc["problems"] if which == "train" else doc["eval"]
        chosen = {t: every[t] for t in ids}
        return {t: p for t, p in chosen.items() if p["k"] in (1, 2)} if which == "train" else chosen
    v1 = {t: p for t, p in B.load_problems("devhard").items() if float(p["difficulty"]) >= 9}
    v2 = B.load_problems("devhard_v2")
    assert len(v1) == 100 and len(v2) == 300 and not set(v1) & set(v2)
    return {**v1, **v2}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="full,res,ac,acj")
    ap.add_argument("--splits", default="train,dev,dh400")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="first N problems per split (a check)")
    ap.add_argument("--ablate", choices=("xprob", "swap"), default=None, help="dev diagnosis only (ABLATE above): canon_dev Mixed problems")
    a = ap.parse_args()
    from run_qa import AC
    h, study = B.setup()
    tok = study.ac_model.target.tokenizer
    labels = [tok.convert_tokens_to_ids(x) for x in ("1", "2", "3")]
    assert [tok.encode(x, add_special_tokens=False) for x in ("1", "2", "3")] == [[i] for i in labels], labels
    assert tok.encode(PREFIX + "2", add_special_tokens=False) == tok.encode(PREFIX, add_special_tokens=False) + [labels[1]]
    side = lambda text: study.ac_model.side_token_count([{"role": "user", "content": text}], [], None)
    joint_cache = {}
    joint_of = lambda p: joint_cache.setdefault((p["task_id"], tuple(p["solver_results"]), tuple(len(r) for r in p["runs"])), B.joint_groups(p, side))
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in a.arms.split(","):
        report = {"arm": arm, "picker": PICKER, "prefix": PREFIX, "labels": labels, "splits": {}}
        for split in a.splits.split(","):
            problems = split_problems(split)
            if a.ablate:
                assert split == "canon_dev", "--ablate is a dev-only diagnosis"
                problems = ablated(problems, a.ablate)
            if a.limit:
                problems = {t: problems[t] for t in sorted(problems)[:a.limit]}
            items = [item(problems[t], perm, arm, split, AC, tok, labels, joint_of) for t in sorted(problems) for perm in PERMS]
            built, failures = B.build_all(h, study, items, a.workers)
            lost = sorted({i.info["task_id"] for i in items} - {i.info["task_id"] for i in built})
            stats = B.quantiles([i.info.get("side_tokens") and sum(i.info["side_tokens"]) or 0 for i in built]) if arm in RATIO else None
            report["splits"][split] = {"problems": len(problems), "items": len(items), "built": len(built), "dropped": len(items) - len(built),
                                       "problems_lost": lost, "failures": failures[:20], "k_items": {str(k): sum(i.info["k"] == k for i in built) for k in range(4)},
                                       "encoder_tokens_per_item": stats}
            if split in ("train", "train2", "canon_train"):
                # train -> m_pick_<arm>_v1; train2 -> m_pick_<arm>_v2 = v1's packet items exactly (read back, sha256-checked) + the fresh
                # draws' items. The v1 packet must exist and is never rewritten.
                if split == "train2":
                    import pickle
                    v1 = B.M / "packets" / f"m_pick_{arm}_v1"
                    sums = dict(line.split()[::-1] for line in open(v1 / "SHA256SUMS") if line.strip())
                    assert hashlib.sha256((v1 / "items.pkl").read_bytes()).hexdigest() == sums["items.pkl"], "v1 packet sha256"
                    old = pickle.load(open(v1 / "items.pkl", "rb"))["train"]
                    assert not {i.info["task_id"] for i in old} & {i.info["task_id"] for i in built}
                    report["splits"][split]["v1_items"] = len(old)
                    built = old + built
                folder = B.M / "packets" / f"m_pick_{arm}_{ {'train': 'v1', 'train2': 'v2', 'canon_train': 'canon'}[split] }"
                assert not (folder / "items.pkl").exists(), f"{folder} exists; a packet is never rewritten"
                folder.mkdir(parents=True, exist_ok=True)
                sha = B.dump(folder / "items.pkl", {"train": built, "held": []})
                (folder / "prepared.json").write_text(json.dumps({"training_examples": len(built), "held_examples": 0, "items_sha256": sha,
                                                                  "builder": "math/recipe/picker_build.py"}, indent=1))
                batch = 24 if split == "canon_train" else 8      # canonical (2026-11-24): 24 examples per update for every arm (3x diagnosis)
                (folder / "build.json").write_text(json.dumps({**report["splits"][split], "items_sha256": sha, "updates_per_pass": len(built) // batch,
                                                               "recipe": {"loss": "picker (-log sum p correct labels)", "batch": batch, "warmup": 50,
                                                                          "schedule": "cosine", "passes": 1}}, indent=1))
                report["splits"][split]["sha256"] = sha
            else:
                name = f"{arm}_{split}" + (f"_{a.ablate}" if a.ablate else "")
                report["splits"][split]["sha256"] = B.dump(OUT / f"{name}.pkl", {"items": built})
            print(json.dumps({arm: {split: {k: v for k, v in report["splits"][split].items() if k != "failures"}}}), flush=True)
        canon = [x[len("canon_"):] for x in a.splits.split(",") if x.startswith("canon_")]
        tag = "_v2" if "train2" in a.splits.split(",") else "_canon_" + "_".join(canon) if canon else ""
        tag += f"_{a.ablate}" if a.ablate else ""
        report["ablation"] = a.ablate
        (OUT / f"build_{arm}{tag}.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
