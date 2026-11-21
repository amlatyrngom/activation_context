"""
Math synthesis clean recipe (2026-11-17): trainer packets and the dev panel, on CPU (this host), from build_data.py's records and
synth_gen.py's teacher syntheses. Every item goes through the trainer's own example builder (run_channel_mixture.checked_example:
72,000-token limit on both reader views, 65,536 encoder positions per part); items past a limit are dropped and counted.

The AC part of one solver run (every phase): ac_part([{"role": "user", "content": <the run rendered as text>}], AC, r) -- the same
text the teacher reads (render_run, 40k rule), in the same one-user-message form as the shared FineWeb warm-up's passages
(generate_reconstruction_samples). rows = clamp(ceil(encoder tokens x r), 2, 4,096): r is the fraction of the run's own length,
as the paper's M1 (ratio 0.1).

  lcrec   long-context reconstruction (compaction/stage1/LCREC.md, applied to the math runs): one item per training run (1,500
          problems x 3 seeds), r drawn per run from {1/10, 1/5} (seeded), reader prompt = the warm-up's reconstruction prompt
          (system RECONSTRUCTION_SYSTEM_PROMPT, user "Passage:\\n" + part + "\\n\\n" + RECONSTRUCTION_INSTRUCTION), target = the run
          text (SFT). Held panel: 50 DEV runs (seeded) at 1/10 and 1/5 (dev runs never train; nothing of the training material is
          held out).
  stage1  KL distillation, one packet per ratio r: one item per (training problem, teacher sample) whose sample stopped
          (finish "stop"). student = [user: task text, instruction, per agent "Agent i\\nIts run:\\n" + PART + "\\n\\nFinal answer:
          <result>", final rule] + the sample; teacher = [user: the full-runs prompt] + the sample (the exact prompt the sample was
          drawn from: asserted token-equal); targets = the sample's own tokens (+ <|im_end|> when vLLM did not return it); loss kl.
          The student's text equals the teacher's with each run replaced by its part (asserted).
  stage2  plain cross-entropy (SFT), one packet per r: per training problem, of its k teacher samples that stopped and are correct
          (lenient parse, math-verify: the teacher-test scorer), the shortest and every other within 1.3x its generated tokens;
          the same student view.
  panel   the dev proxy panel: per dev problem, the teacher's seed-0 dev synthesis (synth_gen.py on dev, stopped), teacher-forced:
          mdev/r10 and mdev/r5 (AC views), mdev/none (the results-only prompt: the paper's text arm). Files panel_r10.pkl,
          panel_r5.pkl, panel_none.pkl, panel.json.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=<repo> CONTINUATION_BENCH_DIR=<repo>/IB/TMP/PAPER_CORPUS_QA/kit/bench \\
      .venv/bin/python -I build_packets.py lcrec  --out PACKETS/m_lcrec_v1
      .venv/bin/python -I build_packets.py stage1 --r 0.1 --gen GEN_DIR --out PACKETS/m_s1_r10_v1
      .venv/bin/python -I build_packets.py stage2 --r 0.1 --gen GEN_DIR --out PACKETS/m_s2_r10_v1
      .venv/bin/python -I build_packets.py panel  --gen DEV_GEN_DIR --out PANELS/m_dev_panel_v1

--joint (arm J, 2026-11-20; stage1 / stage2 / panel, r = 0.1): question-aware joint encoding. One part holds the task text and the
three "Agent i\nIts run:\n<run>\n\nFinal answer: <result>" blocks (joined by blank lines), so the encoder attends across runs; the
student reads [task text, instruction] + PART + [per-agent "Agent i final answer: <result>" lines, final rule]. rows = ceil(r x the
part's encoder tokens). A part over JOINT_LIMIT = 40,960 encoder tokens is split at a run boundary (greedy, contiguous; each part
carries the task text + its runs' blocks), because max_view_rows = 4,096 is a structural setting of the pair (ceil(0.1 x 40,960) =
4,096): rows stay ceil(r x tokens) and no problem is dropped (coordinator, 2026-11-20). Asserted: the parts' blocks, in order, are
exactly the full-runs prompt's agent section (the teacher view is unchanged); the panel keeps the r10 group's item ids (same teacher
targets). make_eval_inputs.py --joint writes the same layout for the eval (math_eval.py arm ac_r10j).

--gen-focus DIR --focus-k 0,1,2 --focus-max N (arm D, 2026-11-20; stage2): more teacher samples (same 9B full-runs teacher, seeds
>= 8) for the training problems whose solver count k is in --focus-k, at any difficulty; for those problems the stage-2 item rule is
replaced by up to N correct samples drawn at random (seeded) from ALL their correct samples (base + --gen-extra + --gen-focus), so the
disagreement / all-fail problems take a large share of the updates; every other problem keeps the recipe rule.

--onpolicy FILES (arm P, 2026-11-20; stage2): the targets are the STUDENT's own samples (math_eval.py ac_r10 rows of the AC r10
recipe on the training problems at >= 8.5, 8 seeds, the eval sampler) in place of the teacher's: only problems where the student
is neither 8/8 nor 0/8 correct (teacher-test scorer), then the stage-2 rule (shortest correct + every other within --within x;
k random at >= --random-min-difficulty). Student view = the recipe's per-run AC view; sample seeds are stored as 200 + seed (they
were drawn from the AC view, so the teacher-prompt spot check, seeds < 100, does not apply).

--resolve-add FILES [--resolve-seeds 8] [--resolve-cap 40000] (arm R, 2026-11-21; stage2): the results-only reader's own re-solves
(math_eval.py "results" rows: the untuned 9B on the results-only prompt, eval sampler, on training problems) added to the recipe's
items: per problem, its correct samples (teacher-test scorer) of at most --resolve-cap target tokens, up to --focus-max drawn at random
(seeded). The target follows the student's AC view (the recipe's per-run ac_r10 layout), as every stage-2 item; sample seeds are
stored as 300 + seed (not teacher-prompt samples: the spot check, seeds < 100, does not apply).
"""
import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import unicodedata
from collections import Counter
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
os.environ.setdefault("CONTINUATION_BENCH_DIR", str(ROOT / "IB/TMP/PAPER_CORPUS_QA/kit/bench"))
for p in (ROOT, Path(os.environ["CONTINUATION_BENCH_DIR"]), ROOT / "IB/TMP/PAPER_COMPACTION/kit", ROOT / "IB/TMP/PAPER_TRAJ_QA/kit",
          ROOT / "IB/ARTIFACTS/PRE_REBUTTAL/math/teacher_test"):
    sys.path.insert(0, str(p))

M = ROOT / "IB/TMP/PRE_REBUTTAL/math_recipe"
DATA = M / "data"
INIT = ROOT / "IB/TMP/PRE_REBUTTAL/compaction_stage1/init/R_res_rq9fr_final"     # s3 .../sec35/runs/R_res_rq9fr/sync/ckpt/final (the shared warm-up)
READER_LIMIT, ENCODER_LIMIT = 72_000, 65_536
JOINT_LIMIT = 40_960            # arm J: encoder tokens per joint part (rows = ceil(0.1 x tokens) <= max_view_rows 4,096)
CHUNK = 4
SEED = 20261117


def load_problems(split: str) -> dict:
    return {r["task_id"]: r for r in map(json.loads, open(DATA / f"problems_{split}.jsonl"))}


def load_gen(folder: Path, arm: str | None = None) -> list[dict]:
    rows = {}
    for path in sorted(Path(folder).glob("gen_*.jsonl")):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if arm is None or r["arm"] == arm:
                rows[r["id"]] = r
    return list(rows.values())


def setup():
    """The pair on CPU (tokenizers, row limits), as prepare_agent_continuation.py builds it."""
    import run_qa
    from activation.ac_model import ActivationContextStudyGenerator
    h = run_qa.harness(str(INIT / "ac"), str(INIT / "reader"))
    study = ActivationContextStudyGenerator(h, run_qa.AC)
    return h, study


def run_part(text: str, ac_name: str, r: float) -> dict:
    from activation.common.ac_parts import ac_part
    return ac_part([{"role": "user", "content": text}], ac_name, r)


def synth_views(problem: dict, ac_name: str, r: float) -> tuple[str, list]:
    """(the full-runs prompt text, the student's content list with each run replaced by its part)."""
    from build_prompts import INSTRUCTION_FULL
    from run_synth1call_v2 import FINAL_RULE
    content, text = [], problem["task_body"] + "\n\n" + INSTRUCTION_FULL + "\n\n"
    for position, (run, result) in enumerate(zip(problem["runs"], problem["solver_results"]), start=1):
        content += [{"type": "text", "text": text + f"Agent {position}\nIts run:\n"}, run_part(run, ac_name, r)]
        text = f"\n\nFinal answer: {result}\n\n"
    content.append({"type": "text", "text": text + FINAL_RULE["deepmath"]})
    flat = "".join(piece["text"] if piece.get("type") == "text" else piece["messages"][0]["content"] for piece in content)
    return flat, content


def joint_block(problem: dict, i: int) -> str:
    return f"Agent {i + 1}\nIts run:\n{problem['runs'][i]}\n\nFinal answer: {problem['solver_results'][i]}"


def joint_part_text(problem: dict, group: list) -> str:
    return problem["task_body"] + "\n\n" + "\n\n".join(joint_block(problem, i) for i in group)


def joint_groups(problem: dict, side_tokens, limit: int = JOINT_LIMIT) -> list:
    """Arm J: the runs grouped into joint parts at run boundaries (greedy, contiguous), each part within `limit` encoder tokens
    (side_tokens(text) = the encoder's token count of the part [user: text]); a single run over the limit stays one part."""
    groups = [[0]]
    for i in range(1, len(problem["runs"])):
        if side_tokens(joint_part_text(problem, groups[-1] + [i])) <= limit:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def joint_texts(problem: dict, groups: list) -> tuple[list, list]:
    """(the student's text pieces around the parts, the parts' texts): texts[0] + part 1 + texts[1] + ... + part n + texts[n]."""
    from build_prompts import INSTRUCTION_FULL
    from run_synth1call_v2 import FINAL_RULE
    assert [i for g in groups for i in g] == list(range(len(problem["runs"]))) and all(groups), groups
    answers = "\n\n".join(f"Agent {i + 1} final answer: {result}" for i, result in enumerate(problem["solver_results"]))
    texts = [problem["task_body"] + "\n\n" + INSTRUCTION_FULL + "\n\n"] + ["\n\n"] * (len(groups) - 1) + ["\n\n" + answers + "\n\n" + FINAL_RULE["deepmath"]]
    parts = [joint_part_text(problem, g) for g in groups]
    # the teacher's full-runs prompt = the same task text and instruction + the agent blocks in order + the final rule
    full, _ = synth_views(problem, "unused", 0.1)
    agents = "\n\n".join(joint_block(problem, i) for i in range(len(problem["runs"])))
    assert full == problem["task_body"] + "\n\n" + INSTRUCTION_FULL + "\n\n" + agents + "\n\n" + FINAL_RULE["deepmath"], problem["task_id"]
    assert "\n\n".join(part[len(problem["task_body"]) + 2:] for part in parts) == agents, problem["task_id"]
    return texts, parts


def joint_views(problem: dict, ac_name: str, r: float, groups: list) -> tuple[str, list]:
    """(the full-runs prompt text, the arm-J student content list)."""
    texts, parts = joint_texts(problem, groups)
    content = [{"type": "text", "text": texts[0]}]
    for part, after in zip(parts, texts[1:]):
        content += [run_part(part, ac_name, r), {"type": "text", "text": after}]
    full, _ = synth_views(problem, ac_name, r)
    return full, content


def target_ids(tokenizer, sample: dict) -> list[int]:
    """The sample's own tokens; a stopped reply ends with <|im_end|> (appended when vLLM left it out)."""
    ids = list(sample["token_ids"])
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if sample["finish"] == "stop" and (not ids or ids[-1] != end):
        if sample.get("stop_reason") not in (None, end):
            raise ValueError(f"{sample['id']}: stopped on {sample.get('stop_reason')!r}, not <|im_end|>")
        ids.append(end)
    return ids


def synth_item(problem: dict, sample: dict, r: float, item_id: str, group: str, ac_name: str, tokenizer, student_text: str | None = None,
               joint: list | None = None):
    """One synthesis item: student = the AC view (arm J: the joint view of `joint` groups; or a plain-text prompt: `student_text`),
    teacher = the full-runs prompt."""
    from activation.ac_model import ActivationContextTrainingItem
    full, content = joint_views(problem, ac_name, r, joint) if joint else synth_views(problem, ac_name, r)
    output = {"role": "assistant", "content": sample["text"]}
    teacher = [{"role": "user", "content": full}]
    student = [{"role": "user", "content": student_text if student_text is not None else content}]
    return ActivationContextTrainingItem(
        item_id=item_id, kind="synthesis", in_context_messages=teacher + [deepcopy(output)], ac_messages=student + [deepcopy(output)],
        in_context_start=1, ac_start=1, assistant_token_ids=[target_ids(tokenizer, sample)], tools=None, weight=1.0,
        dataset_id="deepmath_synthesis", doc_ids=[problem["task_id"]],
        info={"family": "math_synthesis", "source": "math_synthesis", "panel_group": group, "chat_template_kwargs": {"enable_thinking": True},
              "task_id": problem["task_id"], "split": problem["split"], "k": problem["k"], "difficulty": problem["difficulty"], "sample_id": sample["id"],
              "sample_seed": sample["seed"], "generated_tokens": sample["generated_tokens"], "r": r, "ratio": r if student_text is None else None,
              "full_prompt_sha256": hashlib.sha256(full.encode()).hexdigest(), "joint_groups": joint})


def recon_item(problem: dict, seed: int, r: float, item_id: str, group: str, ac_name: str, tokenizer):
    """The warm-up's reconstruction item over one run (compaction/stage1/build_lcrec.py's layout, the run text as the passage)."""
    from activation.ac_model import ActivationContextTrainingItem
    from activation.ac_model.ac_model_study import RECONSTRUCTION_INSTRUCTION, RECONSTRUCTION_SYSTEM_PROMPT
    from activation.ac_model.ac_model_utils import assistant_target_ids
    text = problem["runs"][seed]
    for bad in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
        if bad in text:
            raise ValueError(f"{item_id}: run text holds {bad}")
    output = {"role": "assistant", "content": text}
    ids = assistant_target_ids(tokenizer, output)
    if unicodedata.normalize("NFC", tokenizer.decode(ids)) != unicodedata.normalize("NFC", text + "<|im_end|>"):
        raise ValueError(f"{item_id}: the target tokens do not decode to the run text + <|im_end|>")
    system = [{"role": "system", "content": RECONSTRUCTION_SYSTEM_PROMPT}]
    content = [{"type": "text", "text": "Passage:\n"}, run_part(text, ac_name, r), {"type": "text", "text": f"\n\n{RECONSTRUCTION_INSTRUCTION}"}]
    return ActivationContextTrainingItem(
        item_id=item_id, kind="reconstruct",
        in_context_messages=system + [{"role": "user", "content": f"Passage:\n{text}\n\n{RECONSTRUCTION_INSTRUCTION}"}, output],
        ac_messages=system + [{"role": "user", "content": content}, deepcopy(output)], in_context_start=2, ac_start=2,
        assistant_token_ids=[ids], tools=None, dataset_id="math_long_reconstruction", doc_ids=[problem["task_id"]],
        info={"family": "math_long_reconstruction", "source": "math_long_reconstruction", "panel_group": group, "variant": "reconstruct",
              "task_id": problem["task_id"], "split": problem["split"], "seed": seed, "r": r, "ratio": r})


def build_all(h, study, items: list, workers: int) -> tuple[list, list]:
    """Every item through the trainer's builder and limits (fork workers); (built items, failures). Row counts are checked."""
    import run_channel_mixture as mix
    from run_channel_mixture import ForkPool
    from activation.ac_model import ActivationContextTrainer, ActivationContextTrainingConfig
    mix.READER_LIMIT = READER_LIMIT
    trainer = ActivationContextTrainer(h, ActivationContextTrainingConfig(loss_kind="sft", learning_rate_target_lora=0.0, examples_per_update=8,
                                       num_epochs=1, completion_samples=0, seed=mix.SEED, schedule_total_updates=max(1, len(items) // 8)))
    ac = study.ac_model
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    mix.BUILD_CONTEXT = {"trainer": trainer, "study": study, "scan": True, "output": items}
    built, failures = {}, []
    try:
        with ForkPool(workers) as pool:
            for results in pool.map(mix.example_chunk, [range(i, min(i + CHUNK, len(items))) for i in range(0, len(items), CHUNK)]):
                for value, failure in results:
                    if failure:
                        failures.append(failure)
                        continue
                    item, example = value[:2]
                    rows = [end - start for start, end in example.spans]
                    want = [ac.part_view_rows(req.messages, req.compression_ratio, req.tools) for req in example.part_requests]
                    if rows != want or any(req.compression_ratio != item.info["r"] for req in example.part_requests):
                        raise ValueError(f"{item.item_id}: rows {rows} vs {want}")
                    item.info.update(rows=rows, side_tokens=[ac.side_token_count(req.messages, [], req.tools) for req in example.part_requests],
                                     clamped=sum(n >= ac.config.max_view_rows for n in rows))
                    built[item.item_id] = item
    finally:
        mix.BUILD_CONTEXT = None
    return [built[i.item_id] for i in items if i.item_id in built], failures


def check_teacher_prompt(h, study, item, prompt_ids: list[int]) -> None:
    """The teacher view's prompt tokens equal the ids the sample was generated from."""
    from activation.ac_model import ActivationContextTrainer, ActivationContextTrainingConfig
    trainer = ActivationContextTrainer(h, ActivationContextTrainingConfig(loss_kind="kl", learning_rate_target_lora=0.0, max_example_tokens=10 ** 7))
    example = trainer.build_example(study.ac_model, item)
    n = len(prompt_ids)
    if example.teacher_ids[:n] != prompt_ids or example.teacher_ids[n:] != item.assistant_token_ids[0]:
        raise ValueError(f"{item.item_id}: the teacher view is not the generation prompt + the sample")


def quantiles(values: list) -> dict:
    values = sorted(values)
    return {"n": len(values), "min": values[0], "median": statistics.median(values), "p90": values[int(0.9 * (len(values) - 1))], "max": values[-1],
            "mean": round(statistics.fmean(values), 1)} if values else {"n": 0}


def dump(path: Path, obj) -> str:
    import pickle
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_onpolicy(paths: list, train: dict, n_seeds: int, offset: int = 200, arm: str | None = None):
    """math_eval.py gen_<arm>.jsonl rows (arm P: the student's own samples; arm R: the results-only reader's, offset 300) ->
    ({(task, seed): row}, {task: [sample]}); sample seeds offset + seed."""
    rows = {}
    for path in paths:
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                assert r["task_id"] in train, f"{path}: {r['task_id']} is not a training problem"
                assert arm is None or r["arm"] == arm, f"{r['id']}: arm {r['arm']}, not {arm}"
                assert (r["task_id"], r["seed"]) not in rows, f"{r['id']} twice"
                rows[(r["task_id"], r["seed"])] = r
    per = {}
    for (t, seed), r in rows.items():
        per.setdefault(t, []).append({"id": r["id"], "task_id": t, "seed": offset + seed, "finish": r["finish"], "text": r["text"],
                                      "token_ids": r["token_ids"], "generated_tokens": r["generated_tokens"], "dataset_task": r["dataset_task"],
                                      "arm": r["arm"], "stop_reason": None})
    assert all(len(v) == n_seeds for v in per.values()), "a problem without all its on-policy samples"
    return rows, per


def correct(sample: dict) -> bool:
    """The teacher test's scorer (score_teacher.py): lenient parse, a length stop is unsolved, math-verify against gold + aliases."""
    import score_synth_lenient as lenient
    from score_synth1call import score
    if sample["finish"] != "stop":
        return False
    return score(sample["dataset_task"], lenient.readings("deepmath", sample["text"])["lenient"][0]) >= 1.0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("lcrec", "stage1", "stage2", "panel"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--r", type=float, default=None, help="stage1/stage2: the packet's one ratio (0.1 or 0.2)")
    p.add_argument("--gen", type=Path, help="synth_gen.py output folder (stage1/stage2: train; panel: dev)")
    p.add_argument("--gen-extra", type=Path, default=None,
                   help="stage2 hard8 (2026-11-18): a second synth_gen folder with more teacher samples (seeds 3-7) of the training problems at "
                        ">= --extra-min-difficulty; they join the selection of those problems only (the others keep their 3 samples)")
    p.add_argument("--extra-min-difficulty", type=float, default=8.5)
    p.add_argument("--gen-rat", type=Path, default=None,
                   help="stage2 rationalization (2026-11-19): build_rat.py filter's kept folder (gen_rat_kept.jsonl, seeds >= 100); its samples are added "
                        "to the selection as they are (already correct, leak-filtered and shortest-rule selected per problem); same student / teacher views")
    p.add_argument("--gen-replace", type=Path, default=None,
                   help="stage2 27B targets (2026-11-20): a synth_gen folder of another teacher's samples (the 27B, seeds 0-7, same 9B prompt ids) of the "
                        "training problems at >= --extra-min-difficulty; for every problem it covers, ALL the --gen / --gen-extra samples are replaced by "
                        "these (the others keep theirs); the selection rule is unchanged")
    p.add_argument("--random-min-difficulty", type=float, default=None,
                   help="stage2 variant (2026-11-19): on problems at >= this difficulty keep as many correct samples as the shortest rule keeps "
                        "there (its within --within set), drawn without replacement from ALL correct samples (seeded by task id): same data size, "
                        "no length bias; the other problems keep the shortest rule")
    p.add_argument("--arm", default=None, help="the synth_gen arm to read (default: every arm in --gen)")
    p.add_argument("--within", type=float, default=1.3, help="stage2: keep correct samples up to this multiple of the shortest")
    p.add_argument("--held", type=int, default=50, help="lcrec: dev runs in the reconstruction panel")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="first N problems only (a smoke packet)")
    p.add_argument("--gen-focus", type=Path, default=None, help="stage2, arm D: extra teacher samples (seeds >= 8) of the --focus-k problems")
    p.add_argument("--focus-k", default="0,1,2")
    p.add_argument("--focus-max", type=int, default=8)
    p.add_argument("--onpolicy", type=Path, nargs="+", default=None, help="stage2, arm P: math_eval.py gen_ac_r10.jsonl files (the student's samples)")
    p.add_argument("--onpolicy-seeds", type=int, default=8)
    p.add_argument("--onpolicy-add", type=Path, nargs="+", default=None,
                   help="stage2 with --gen-focus (arm D+P, 2026-11-21): add the student's correct samples on its mixed problems as focus items")
    p.add_argument("--resolve-add", type=Path, nargs="+", default=None,
                   help="stage2 (arm R, 2026-11-21): add the results-only reader's correct re-solves (math_eval.py gen_results.jsonl)")
    p.add_argument("--resolve-seeds", type=int, default=8)
    p.add_argument("--resolve-cap", type=int, default=40_000, help="arm R: drop correct samples with more target tokens than this")
    p.add_argument("--joint", action="store_true", help="arm J: joint question-aware parts (stage1 / stage2 / panel; r 0.1)")
    p.add_argument("--panel-tasks-from", type=Path, default=None, help="panel: only the problems of this panel pickle (e.g. panel64's panel_r10.pkl)")
    p.add_argument("--longest", type=int, default=0, help="stage1/stage2 --joint: only the N items with the longest joint part + the N with the most encoder tokens (memory smoke packet)")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(f"{a.out} exists: use a new name")
    splits = json.loads((DATA / "splits.json").read_text())
    excluded = set(splits["dev"]) | set(splits["test"]["dmext"]) | set(splits["test"]["dmhard"])
    train_ids = set(splits["train"])
    h, study = setup()
    tok, ac_name = study.tokenizer, study.ac_name
    side = lambda text: study.ac_model.side_token_count([{"role": "user", "content": text}], [], None)
    groups_of: dict = {}

    def joint_of(problem: dict):
        if not a.joint:
            return None
        if problem["task_id"] not in groups_of:
            groups_of[problem["task_id"]] = joint_groups(problem, side)
        return groups_of[problem["task_id"]]
    if a.joint:
        assert a.phase in ("stage1", "stage2", "panel") and (a.phase == "panel" or a.r == 0.1), "--joint: stage1 / stage2 / panel at r 0.1"
    items, held, report = [], [], {"phase": a.phase, "seed": SEED, "init_pair": str(INIT), "data_sha256": {n: (DATA / f"{n}.sha256").read_text().split()[0]
                                                                                                           for n in ("problems_train.jsonl", "problems_dev.jsonl", "splits.json")}}
    if a.phase == "lcrec":
        train, dev = load_problems("train"), load_problems("dev")
        tasks = sorted(train)[:a.limit] if a.limit else sorted(train)
        left_out = []                                             # runs whose text holds a chat-control string (cannot be a plain-text target)
        for task_id in tasks:
            for seed in (0, 1, 2):
                r = (0.1, 0.2)[random.Random(f"{SEED}:lcrec:{task_id}:{seed}").randrange(2)]
                try:
                    items.append(recon_item(train[task_id], seed, r, f"mlcrec:{task_id}#s{seed}", "mlcrec/train", ac_name, tok))
                except ValueError as error:
                    left_out.append(str(error)[:200])
        report["left_out_runs"] = left_out
        clean = [(t, s) for t in dev for s in (0, 1, 2) if len(dev[t]["runs"][s]) < 100_000           # the panel must build whole: runs under 100k characters
                 and not any(b in dev[t]["runs"][s] for b in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"))]
        keys = random.Random(f"{SEED}:lcrec:held").sample(sorted(clean), a.held)
        for task_id, seed in sorted(keys):
            for label, r in (("r10", 0.1), ("r5", 0.2)):
                held.append(recon_item(dev[task_id], seed, r, f"panel:mlcrec/{label}:{task_id}#s{seed}", f"mlcrec/{label}", ac_name, tok))
    elif a.phase in ("stage1", "stage2"):
        assert a.r in (0.1, 0.2) and (a.gen or a.onpolicy), "--r 0.1|0.2 and --gen (or --onpolicy)"
        train = load_problems("train")
        if a.onpolicy:
            assert a.phase == "stage2" and not (a.gen_extra or a.gen_replace or a.gen_rat or a.joint), "--onpolicy: stage2 alone"
            rows, per = load_onpolicy(a.onpolicy, train, a.onpolicy_seeds)
            n_ok = {t: sum(correct(x) for x in v) for t, v in per.items()}
            band = lambda t: "d8.5" if float(train[t]["difficulty"]) == 8.5 else ("ge9" if float(train[t]["difficulty"]) >= 9 else "lt8.5")
            mixed = {t for t, n in n_ok.items() if 0 < n < a.onpolicy_seeds}
            report["onpolicy"] = {"files": [str(x) for x in a.onpolicy], "samples": len(rows), "problems": len(per),
                                  "problems_by_correct": {str(k): sum(1 for n in n_ok.values() if n == k) for k in range(a.onpolicy_seeds + 1)},
                                  "mixed_by_band": {b: sum(1 for t in mixed if band(t) == b) for b in ("d8.5", "ge9", "lt8.5")},
                                  "problems_by_band": {b: sum(1 for t in per if band(t) == b) for b in ("d8.5", "ge9", "lt8.5")},
                                  "student_accuracy": sum(n_ok.values()) / len(rows), "finish": dict(Counter(x["finish"] for v in per.values() for x in v))}
            samples = [x for t in sorted(mixed) for x in per[t]]
        else:
            samples = [s for s in load_gen(a.gen, a.arm) if s["task_id"] in train]
            assert all(s["seed"] in (0, 1, 2) for s in samples), "--gen holds the three base samples (seeds 0-2)"
        if a.gen_extra:
            assert a.phase == "stage2", "--gen-extra is a stage-2 option"
            extra = [s for s in load_gen(a.gen_extra) if s["task_id"] in train]
            assert all(s["seed"] >= 3 for s in extra), "--gen-extra holds seeds >= 3 only"
            assert all(float(train[s["task_id"]]["difficulty"]) >= a.extra_min_difficulty for s in extra), "an extra sample below the difficulty floor"
            hard = {t for t in train if float(train[t]["difficulty"]) >= a.extra_min_difficulty}
            per = Counter(s["task_id"] for s in extra)
            report["extra"] = {"folder": str(a.gen_extra), "samples": len(extra), "problems": len(per), "hard_problems": len(hard),
                               "hard_problems_without_extra": len(hard - set(per)), "samples_per_problem": dict(Counter(per.values())),
                               "finish": dict(Counter(s["finish"] for s in extra))}
            samples += extra
        focus = set()
        if a.gen_focus:
            assert a.phase == "stage2" and not a.gen_replace, "--gen-focus: stage2, not with --gen-replace"
            ks = {int(k) for k in a.focus_k.split(",")}
            focus = {t for t in train if train[t]["k"] in ks}
            more = [s for s in load_gen(a.gen_focus) if s["task_id"] in train]
            assert all(s["seed"] >= 8 for s in more), "--gen-focus holds seeds >= 8 only"
            assert {s["task_id"] for s in more} <= focus, "a --gen-focus sample outside the focus problems"
            per = Counter(s["task_id"] for s in more)
            report["focus"] = {"folder": str(a.gen_focus), "k": sorted(ks), "max_items": a.focus_max, "problems": len(focus),
                               "problems_with_samples": len(per), "samples": len(more), "samples_per_problem": dict(Counter(per.values())),
                               "finish": dict(Counter(s["finish"] for s in more))}
            samples += more
        if a.gen_replace:
            assert a.phase == "stage2", "--gen-replace is a stage-2 option"
            rep = [s for s in load_gen(a.gen_replace) if s["task_id"] in train]
            assert all(float(train[s["task_id"]]["difficulty"]) >= a.extra_min_difficulty for s in rep), "a replacement sample below the difficulty floor"
            chat_sha = {r["task_id"]: r["chat_text_sha256"] for r in map(json.loads, open(DATA / "prompts_train.jsonl")) if r["condition"] == "full"}
            assert all(s["chat_text_sha256"] == chat_sha[s["task_id"]] for s in rep), "a replacement sample from another prompt"
            replaced = {s["task_id"] for s in rep}
            old = [s for s in samples if s["task_id"] in replaced]
            hard = {t for t in train if float(train[t]["difficulty"]) >= a.extra_min_difficulty}
            band = lambda t: "d8.5" if float(train[t]["difficulty"]) == 8.5 else "ge9"
            solved = {}
            for name, pool in (("old", old), ("new", rep)):
                ok = {s["task_id"] for s in pool if correct(s)}
                solved[name] = {b: sum(1 for t in replaced if band(t) == b and t in ok) for b in ("d8.5", "ge9")}
                solved[name + "_correct_samples"] = sum(1 for s in pool if correct(s))
            report["replace"] = {"folder": str(a.gen_replace), "models": dict(Counter(s.get("model") for s in rep)), "samples": len(rep),
                                 "problems": len(replaced), "hard_problems": len(hard), "hard_problems_not_replaced": len(hard - replaced),
                                 "samples_per_problem": dict(Counter(Counter(s["task_id"] for s in rep).values())), "seeds": sorted({s["seed"] for s in rep}),
                                 "finish": dict(Counter(s["finish"] for s in rep)), "replaced_samples": len(old),
                                 "problems_by_band": {b: sum(1 for t in replaced if band(t) == b) for b in ("d8.5", "ge9")},
                                 "problems_with_a_correct_sample": solved}
            samples = [s for s in samples if s["task_id"] not in replaced] + rep
        prompts = {r["task_id"]: r["prompt_token_ids"] for r in map(json.loads, open(DATA / "prompts_train.jsonl")) if r["condition"] == "full"}
        by_task: dict = {}
        for s in samples:
            by_task.setdefault(s["task_id"], []).append(s)
        tasks = sorted(by_task)[:a.limit] if a.limit else sorted(by_task)
        report["samples"] = {"read": len(samples), "problems": len(by_task), "finish": dict(Counter(s["finish"] for s in samples))}
        chosen = []
        if a.phase == "stage1":
            for task_id in tasks:
                chosen += [s for s in sorted(by_task[task_id], key=lambda s: s["seed"]) if s["finish"] == "stop"]
        else:
            kept_by_k, n_correct = Counter(), 0
            for task_id in tasks:
                good = sorted((s for s in by_task[task_id] if correct(s)), key=lambda s: (s["generated_tokens"], s["seed"]))
                n_correct += len(good)
                if good and task_id in focus:
                    keep = random.Random(f"{SEED}:focus:{task_id}").sample(good, min(a.focus_max, len(good)))
                    chosen += keep
                    kept_by_k[f"focus{len(keep)}"] += 1
                elif good and a.random_min_difficulty is not None and float(train[task_id]["difficulty"]) >= a.random_min_difficulty:
                    shortest_rule = [s for s in good if s["generated_tokens"] <= a.within * good[0]["generated_tokens"]]
                    keep = random.Random(f"{SEED}:random_correct:{task_id}").sample(good, min(len(shortest_rule), len(good)))
                    chosen += keep
                    kept_by_k[f"random{len(keep)}"] += 1
                    audit = report.setdefault("random_audit", {"problems": 0, "items": 0, "target_tokens_random": [], "target_tokens_shortest_rule": []})
                    audit["problems"] += 1; audit["items"] += len(keep)
                    audit["target_tokens_random"] += [s["generated_tokens"] for s in keep]
                    audit["target_tokens_shortest_rule"] += [s["generated_tokens"] for s in shortest_rule]
                elif good:
                    keep = [s for s in good if s["generated_tokens"] <= a.within * good[0]["generated_tokens"]]
                    chosen += keep
                    kept_by_k[str(len(keep))] += 1
            if a.onpolicy_add:                                    # arm D+P: on the student's mixed problems (1..n-1 of n correct), up to --focus-max of its
                assert focus, "--onpolicy-add goes with --gen-focus"   # correct samples drawn at random (D's focus treatment), added to D's items
                _, op = load_onpolicy(a.onpolicy_add, train, a.onpolicy_seeds)
                n_ok = {t: sum(correct(x) for x in v) for t, v in op.items()}
                mixed = sorted(t for t, n in n_ok.items() if 0 < n < a.onpolicy_seeds)
                added = []
                for task_id in mixed:
                    good = sorted((x for x in op[task_id] if correct(x)), key=lambda x: (x["generated_tokens"], x["seed"]))
                    added += random.Random(f"{SEED}:onpolicy_add:{task_id}").sample(good, min(a.focus_max, len(good)))
                report["onpolicy_add"] = {"files": [str(x) for x in a.onpolicy_add], "samples": sum(len(v) for v in op.values()), "problems": len(op),
                                          "problems_by_correct": {str(k): sum(1 for n in n_ok.values() if n == k) for k in range(a.onpolicy_seeds + 1)},
                                          "mixed_problems": len(mixed), "mixed_in_d_focus": sum(1 for t in mixed if t in focus),
                                          "mixed_by_k": dict(sorted(Counter(str(train[t]["k"]) for t in mixed).items())),
                                          "items_requested": len(added), "d_items_requested": len(chosen)}
                chosen += added
            if a.resolve_add:                                     # arm R: the results-only reader's correct re-solves (<= --resolve-cap target tokens),
                _, rs = load_onpolicy(a.resolve_add, train, a.resolve_seeds, offset=300, arm="results")   # up to --focus-max per problem
                ok = {t: [x for x in v if correct(x)] for t, v in rs.items()}
                added, by_k = [], {}
                for task_id in sorted(rs):
                    good = sorted(ok[task_id], key=lambda x: (x["generated_tokens"], x["seed"]))
                    fit = [x for x in good if len(target_ids(tok, x)) <= a.resolve_cap]
                    keep = random.Random(f"{SEED}:resolve_add:{task_id}").sample(fit, min(a.focus_max, len(fit)))
                    added += keep
                    b = by_k.setdefault(str(train[task_id]["k"]), {"problems": 0, "samples": 0, "finish_length": 0, "correct": 0, "problems_with_correct": 0,
                                                                   "correct_over_cap": 0, "items": 0, "problems_with_items": 0})
                    b["problems"] += 1; b["samples"] += len(rs[task_id]); b["finish_length"] += sum(x["finish"] == "length" for x in rs[task_id])
                    b["correct"] += len(good); b["problems_with_correct"] += bool(good); b["correct_over_cap"] += len(good) - len(fit)
                    b["items"] += len(keep); b["problems_with_items"] += bool(keep)
                report["resolve_add"] = {"files": [str(x) for x in a.resolve_add], "samples": sum(len(v) for v in rs.values()), "problems": len(rs),
                                         "cap_target_tokens": a.resolve_cap, "max_per_problem": a.focus_max, "by_k": dict(sorted(by_k.items())),
                                         "items_requested": len(added), "recipe_items_requested": len(chosen),
                                         "target_tokens": quantiles([len(target_ids(tok, x)) for x in added])}
                chosen += added
            if focus:                                             # the focus problems: with >= 1 correct sample out of the 3 base samples vs out of all, by k
                fk = {}
                for task_id in tasks:
                    if task_id not in focus:
                        continue
                    b = fk.setdefault(str(train[task_id]["k"]), {"problems": 0, "correct_of_3": 0, "correct_of_all": 0, "samples": 0, "items": 0})
                    b["problems"] += 1; b["samples"] += len(by_task[task_id])
                    b["correct_of_3"] += any(correct(s) for s in by_task[task_id] if s["seed"] <= 2)
                    b["correct_of_all"] += any(correct(s) for s in by_task[task_id])
                for s in chosen:
                    if s["task_id"] in focus:
                        fk[str(train[s["task_id"]]["k"])]["items"] += 1
                report["focus"]["by_k"] = fk
                report["focus"]["items"] = sum(b["items"] for b in fk.values())
                report["focus"]["items_share"] = report["focus"]["items"] / max(1, len(chosen))
            if a.gen_extra:                                       # problems with >= 1 correct sample: out of the 3 base samples vs out of all, by band
                bands = {}
                for task_id in tasks:
                    band = "d8.5" if float(train[task_id]["difficulty"]) == 8.5 else ("ge9" if float(train[task_id]["difficulty"]) >= 9 else "lt8.5")
                    ok3 = any(correct(s) for s in by_task[task_id] if s["seed"] <= 2)
                    okall = any(correct(s) for s in by_task[task_id])
                    b = bands.setdefault(band, {"problems": 0, "correct_of_3": 0, "correct_of_all": 0, "samples": 0})
                    b["problems"] += 1; b["correct_of_3"] += ok3; b["correct_of_all"] += okall; b["samples"] += len(by_task[task_id])
                report["bands"] = bands
            report["selection_random_min_difficulty"] = a.random_min_difficulty
            if "random_audit" in report:                          # the variant's problems: same item count, generated-token quantiles vs the shortest rule
                audit = report["random_audit"]
                audit["target_tokens_random"] = quantiles(audit["target_tokens_random"])
                audit["target_tokens_shortest_rule"] = quantiles(audit["target_tokens_shortest_rule"])
            report["selection"] = {"rule": f"per problem: the shortest correct sample (lenient parse, math-verify) and every other correct one within {a.within}x its generated tokens"
                                           + (f"; at difficulty >= {a.random_min_difficulty}: one correct sample drawn at random (seeded)" if a.random_min_difficulty is not None else ""),
                                   "correct_samples": n_correct, "problems_with_a_correct_sample": sum(kept_by_k.values()), "problems_by_kept_count": dict(kept_by_k)}
        if a.gen_rat:
            assert a.phase == "stage2", "--gen-rat is a stage-2 option"
            rat = [json.loads(line) for line in open(a.gen_rat / "gen_rat_kept.jsonl")]
            assert all(s["task_id"] in train and s["seed"] >= 100 and s["condition"] == "rat" for s in rat)
            assert len({s["id"] for s in rat}) == len(rat)
            report["rat"] = {"folder": str(a.gen_rat), "items": len(rat), "problems": len({s["task_id"] for s in rat}),
                             "filter_sha256": hashlib.sha256((a.gen_rat / "filter.json").read_bytes()).hexdigest(),
                             "kept_sha256": hashlib.sha256((a.gen_rat / "gen_rat_kept.jsonl").read_bytes()).hexdigest(),
                             "problems_with_ordinary_items": len({s["task_id"] for s in rat} & {s["task_id"] for s in chosen})}
            chosen += rat
        label = "r10" if a.r == 0.1 else "r5"
        for s in chosen:
            items.append(synth_item(train[s["task_id"]], s, a.r, f"m{a.phase[-1]}:{s['task_id']}#s{s['seed']}", f"m{a.phase}/{label}", ac_name, tok,
                                    joint=joint_of(train[s["task_id"]])))
            if a.gen_replace:
                items[-1].info["sample_model"] = s.get("model", "Qwen/Qwen3.5-9B")
        for item in [i for i in items if i.info["sample_seed"] < 100][:24]:   # the teacher view = the generation prompt + the sample (spot check of 24;
            check_teacher_prompt(h, study, item, prompts[item.info["task_id"]])  # rationalized targets come from another prompt: not checked)
        if a.gen_replace:                                         # and 24 of the replacement (27B) items
            for item in [i for i in items if i.info.get("sample_model", "Qwen/Qwen3.5-9B") != "Qwen/Qwen3.5-9B"][:24]:
                check_teacher_prompt(h, study, item, prompts[item.info["task_id"]])
        for item in items:
            flat, content = synth_views(train[item.info["task_id"]], ac_name, a.r)
            if item.in_context_messages[0]["content"] != flat:
                raise ValueError(f"{item.item_id}: the teacher's prompt is not the full-runs prompt")
            if a.joint:                                           # the student's parts = the joint layout's parts (joint_texts asserts them)
                texts, parts = joint_texts(train[item.info["task_id"]], item.info["joint_groups"])
                got = item.ac_messages[0]["content"]
                if [x["messages"][0]["content"] for x in got if x.get("type") != "text"] != parts or [x["text"] for x in got if x.get("type") == "text"] != texts:
                    raise ValueError(f"{item.item_id}: the student's joint view is not the layout's")
            elif "".join(x["text"] if x.get("type") == "text" else x["messages"][0]["content"] for x in item.ac_messages[0]["content"]) != flat:
                raise ValueError(f"{item.item_id}: the student's text with runs restored is not the teacher's prompt")
        if a.longest:                                             # memory smoke: the items with the longest joint part
            assert a.joint
            parts_of = lambda i: [side(t) for t in joint_texts(train[i.info["task_id"]], i.info["joint_groups"])[1]]
            fits = [i for i in items if len(prompts[i.info["task_id"]]) + len(i.assistant_token_ids[0]) <= READER_LIMIT]   # the teacher view's limit
            by_part = sorted(fits, key=lambda i: (max(parts_of(i)), len(i.assistant_token_ids[0])), reverse=True)[:a.longest]
            by_total = [i for i in sorted(fits, key=lambda i: (sum(parts_of(i)), len(i.assistant_token_ids[0])), reverse=True) if i not in by_part][:a.longest]
            items = by_part + by_total                        # the longest single part, then the most encoder tokens per item
    else:
        assert a.gen, "--gen (the dev teacher syntheses)"
        dev = load_problems("dev")
        results_prompt = {r["task_id"]: r["prompt"] for r in map(json.loads, open(DATA / "prompts_dev.jsonl")) if r["condition"] == "results"}
        samples = {s["task_id"]: s for s in load_gen(a.gen, a.arm) if s["seed"] == 0 and s["task_id"] in dev}
        report["samples"] = {"seed0": len(samples), "finish": dict(Counter(s["finish"] for s in samples.values()))}
        if a.panel_tasks_from:
            import pickle
            keep = {i.info["task_id"] for i in pickle.load(open(a.panel_tasks_from, "rb"))["items"]}
            samples = {t: s for t, s in samples.items() if t in keep}
            report["panel_tasks_from"] = {"file": str(a.panel_tasks_from), "problems": len(keep)}
        for task_id in sorted(samples):
            s = samples[task_id]
            if s["finish"] != "stop":
                continue
            if a.joint:                                           # arm J: the r10 group only, same item ids as the per-run panel
                items.append(synth_item(dev[task_id], s, 0.1, f"mdev/r10:{task_id}", "mdev/r10", ac_name, tok, joint=joint_of(dev[task_id])))
                continue
            for label, r in (("r10", 0.1), ("r5", 0.2)):
                items.append(synth_item(dev[task_id], s, r, f"mdev/{label}:{task_id}", f"mdev/{label}", ac_name, tok))
            items.append(synth_item(dev[task_id], s, 0.1, f"mdev/none:{task_id}", "mdev/none", ac_name, tok, student_text=results_prompt[task_id]))
    tasks_out = {i.info["task_id"] for i in items + held}
    if a.phase == "panel":
        assert not tasks_out & (train_ids | set(splits["test"]["dmext"]) | set(splits["test"]["dmhard"])), "a non-dev problem in the panel"
    else:
        assert not {i.info["task_id"] for i in items} & excluded, "a dev/test problem in the training items"
        assert {i.info["task_id"] for i in items} <= train_ids
        assert not {i.info["task_id"] for i in held} & train_ids, "a training problem in the held panel"
    built, failures = build_all(h, study, items + held, a.workers)
    held_ids = {i.item_id for i in held}
    held_built = [i for i in built if i.item_id in held_ids]
    if len(held_built) != len(held):
        raise ValueError(f"held items failed: {[f for f in failures if f['id'].startswith('panel:')][:3]}")
    built = [i for i in built if i.item_id not in held_ids]
    if a.phase == "panel":                                        # a dev problem enters the panel only with all three views
        complete = {t for t, n in Counter(i.info["task_id"] for i in built).items() if n == (1 if a.joint else 3)}
        report["panel_dropped_problems"] = sorted({i.info["task_id"] for i in built} - complete | {f["id"].split(":", 1)[1] for f in failures})
        built = [i for i in built if i.info["task_id"] in complete]
    a.out.mkdir(parents=True)
    report.update({"items_requested": len(items), "items": len(built), "dropped": dict(Counter(f["error"][:90] for f in failures)), "failures": failures[:50],
                   "problems": len({i.info["task_id"] for i in built}), "by_group": dict(Counter(i.info["panel_group"] for i in built)),
                   "target_tokens": quantiles([i.info["target_tokens"] for i in built]), "reader_tokens": quantiles([i.info["reader_tokens"] for i in built]),
                   "rows_per_item": quantiles([sum(i.info["rows"]) for i in built if i.info.get("rows")]),
                   "clamped_parts": sum(i.info.get("clamped", 0) for i in built), "r_counts": dict(Counter(str(i.info["r"]) for i in built))})
    if "resolve_add" in report:                                   # arm R: the re-solve items that survived the build, their share
        r_built = [i for i in built if 300 <= i.info["sample_seed"] < 400]
        report["resolve_add"].update({"items": len(r_built), "items_share": len(r_built) / max(1, len(built)),
                                      "items_by_k": dict(sorted(Counter(str(train[i.info["task_id"]]["k"]) for i in r_built).items())),
                                      "target_tokens_built": quantiles([i.info["target_tokens"] for i in r_built])})
    if a.joint:
        rows_ok = [sum(i.info["rows"]) == sum(math.ceil(0.1 * n) for n in i.info["side_tokens"]) for i in built]
        report["joint"] = {"limit": JOINT_LIMIT, "problems": len(groups_of), "parts_per_problem": dict(Counter(str(len(g)) for g in groups_of.values())),
                           "multi_part_problems": sorted(t for t, g in groups_of.items() if len(g) > 1),
                           "items_with_rows_ceil_0.1": sum(rows_ok), "items": len(built),
                           "part_side_tokens": quantiles([n for i in built for n in i.info["side_tokens"]])}
    if a.phase == "panel":
        for label in (("r10",) if a.joint else ("r10", "r5", "none")):
            report[f"panel_{label}_sha256"] = dump(a.out / f"panel_{label}.pkl", {"items": [i for i in built if i.info["panel_group"] == f"mdev/{label}"]})
        (a.out / "panel.json").write_text(json.dumps(report, indent=1))
    else:
        updates = len(built) // 8
        report.update({"updates_per_pass": updates, "leftover_items": len(built) - 8 * updates,
                       "recipe": {"loss": "sft" if a.phase in ("lcrec", "stage2") else "kl", "encoder_lr": 5e-5, "reader_lr": 0, "warmup": 50,
                                  "schedule": "cosine", "batch": 8, "passes": 1}})
        report["items_sha256"] = dump(a.out / "items.pkl", {"train": built, "held": []})
        if held_built:
            report["held_panel_sha256"] = dump(a.out / "held_panel.pkl", {"items": held_built})
            report["held_items"] = len(held_built)
        (a.out / "prepared.json").write_text(json.dumps({"training_examples": len(built), "held_examples": len(held_built), "items_sha256": report["items_sha256"],
                                                         "builder": "math/recipe/build_packets.py " + a.phase}, indent=1))
        (a.out / "build.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
