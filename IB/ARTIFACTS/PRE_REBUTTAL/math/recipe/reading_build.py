"""
Math reading stage (2026-11-25, math/READING_STAGE.md), CPU on this host: R_math_lcrec_final -> reading stage (KL to the untuned 9B
reading the full run(s) and answering a question about them, no thinking, short answer) -> the canonical picker. Two arms with the
same runs, the same item count and the same budget: "fixed" (the user's question templates) and "gen" (questions written by a model).

The encoder view is EXACTLY the picker's: each run is one AC part ac_part([{"role": "user", "content": <the run text>}], AC, 0.1),
the run text being build_data's render_run (the solver's reasoning without think tags, "[call NAME ARGS]" tool calls, "[result]\\n..."
tool results; no task text and no final-answer line: submit_answer calls and their results are dropped). The question is never in
the encoder's input: it is text in the reader's prompt after the part(s). The reader also reads the problem statement (as the picker).
Teacher = the same prompt with each part replaced by the run text (asserted), the untuned 9B, enable_thinking False.

Phases (outputs under math_recipe/reading/):
  turns     per run, the turn boundaries: render_run's blocks grouped by solver step (a turn = one assistant step and the tool results
            that follow it; empty turns, e.g. a bare submit_answer step, are not counted); asserted to join back to the stored run text.
            From the raw solver rollouts (python -I: downloaded data).                      -> turns_<split>.jsonl
  spec      the item specs: train = every usable canonical-train run x ITEMS_PER_RUN (two different training templates per run, each
            with its span); dev panel = PANEL_N items per template 1..10 + PANEL_N generated-question spans (dev runs only)   -> spec_<split>.jsonl
  wprompts  the question-writer prompts (arm gen), 9B chat template, no thinking            -> prompts_writer_<split>.jsonl
  aprompts  the 9B answer prompts: --arm fixed (templates) or --arm gen (--writer GEN_DIR: the filtered written questions)
                                                                                             -> prompts_answer_<arm>_<split>.jsonl (+ questions_gen_<split>.jsonl)
  packet    trainer packets (KL, reader frozen) from the answers of BOTH arms: only items both arms have (same runs, same count)
            -> packets/m_read_<arm>_v1/ (items.pkl, prepared.json, build.json, SHA256SUMS)
  panel     dev held-out panel: panel_rd.pkl (AC view, groups rd/tNN and rd/gen) and panel_rdnone.pkl (the same prompt without the run)
            -> packets/m_read_panel_v1/
  probe     the answer-fidelity probe items (dev): A = one run, "What is this run's final answer?" (greedy decode, probe_gen.py);
            B = two runs, "Do these two runs reach the same final answer?" yes / no (label log-probs, picker_score.py); each in the
            AC view (r 0.1) and the full-text view; never the problem statement (the answer must come from the run).
            -> data/reading_probe/probeA_{ac,full}_dev.pkl, data/picker_v1/probeB_{ac,full}_dev.pkl

    CUDA_VISIBLE_DEVICES= .venv/bin/python -I reading_build.py turns --split canon_train   (canon_dev)
    ... spec --split canon_train ; wprompts --split canon_train ; aprompts --arm fixed --split canon_train ; aprompts --arm gen --writer DIR ...
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_argv, sys.argv = sys.argv, sys.argv[:1]              # build_data reads its OUT from argv[1] at import
import build_packets as B  # noqa: E402  (sets the kit paths)
import build_data as BD  # noqa: E402
sys.argv = _argv
from tqa_sft_prep_runs import run_steps, tool_text, WITHHELD, render_run  # noqa: E402
from build_prompts import CAP  # noqa: E402

M = B.M
RD = M / "reading"
SEED = 20261125
ITEMS_PER_RUN = 2
PANEL_N = 100
R = 0.1
MAX_ANSWER_TOKENS = 320
MAX_QUESTION_TOKENS = 96
# Answers kept as KL targets: those that ended on their own and those that reached the 320-token cap (dev: 18% of the fixed arm's
# answers, most for templates 4 and 6); teacher-forced KL on a capped answer's tokens is still the 9B's own distribution.
ANSWER_OK = ("stop", "length")
BAD = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")

# The user's templates (2026-11-25), verbatim; {i}, {j} are turn numbers ("turns i–j" reads "turn i" when i = j).
TEMPLATES = {
    1: "Explain the reasoning in turns {i}–{j}: what was the run trying to do, and how?",
    2: "Why did the run take the approach it took in turn {j}?",
    3: "What did the run conclude from the result in turn {j}, and does the result support that conclusion?",
    4: "What had the run established by the end of turn {j}? List its intermediate results and how it got each.",
    5: "Summarise the run's approach, and how and why it changed over the run.",
    6: "What is the run's final answer, and what is the chain of reasoning that leads to it?",
    7: "What assumptions does the run make, and where?",
    8: "Is there anything in turns {i}–{j} that looks wrong or unjustified? Explain.",
    9: "How much should one trust this run's final answer, and why?",
    10: "Where do runs A and B first diverge in their reasoning, and why?",
}
TRAIN_TEMPLATES = (1, 2, 3, 4, 5, 6, 7, 9)            # 8 and 10 are held out (generalization only)
WHOLE = {5, 6, 7, 9}                                  # about the whole run; 1 / 8 take a span i–j; 2 / 3 / 4 a turn j
STYLE = (1, 2, 3, 4, 5, 6, 7)                         # the writer's style examples are drawn from these

INTRO = ("Below is one agent's run on this problem: its reasoning, its tool calls (shown as [call ...]) and the tool results (shown as "
         "[result]). The run is a sequence of turns, numbered from 1: in each turn the agent reasons and may call a tool and read its "
         "result; the last turn ends the run. This run has {n}.")
INTRO2 = ("Below are two agents' runs on this problem, run A and run B: their reasoning, their tool calls (shown as [call ...]) and the "
          "tool results (shown as [result]). Each run is a sequence of turns, numbered from 1: in each turn the agent reasons and may "
          "call a tool and read its result; the last turn ends the run. Run A has {na} and run B has {nb}.")
RULE = "Answer the question directly, in at most 200 words."

WRITER = """You write one question about an agent's run on a math problem. Another model will answer your question by reading the run, so the question must make it explain the run's reasoning.

The problem:
{problem}

The run, split into numbered turns (in each turn the agent reasons and may call a tool, shown as [call ...], and read its result, shown as [result]):

{turns}

Write ONE question about {focus}, beginning with "{opener}". Ask about the reasoning: what the run was trying to do and why, what it concluded and on what grounds, what it had established and how, how its approach developed. Refer to turns by number when it helps. Questions in the style wanted (about other parts of other runs):
{examples}

Rules:
- The reader must get the content from the run, so the question must not give it away: never state what the run concluded, found or answered, and no values, formulas, numbers, methods or theorems of the run. Ask "What did the run conclude in turn 3, and on what grounds?", not "Why did the run conclude that the series converges?". Refer to the part of the run only by its turn numbers and generic words ("the computation in turn 3", "the result it got there", "its change of plan"): never name an object, quantity, method, theorem, tool, library or step of the run. Say only which part of the run to explain and what to explain about it.
- No narrow lookups such as "What did turn 7 return?" or "What value did the code print?".
- Do not ask whether the run or its answer is right, wrong, trustworthy or convincing, whether anything in it is mistaken or unjustified, or which run is better.
- Ask about this run only (no other runs).
- Do not copy an example.

Reply with the question only, on one line, beginning with "{opener}"."""
# The writer's assigned opening words (one per example, uniform): without them the 9B writes almost every question as "How did the
# reasoning in turn j evolve from ... to ...?" (dev check, 2026-11-25).
OPENERS = ("Why", "What", "How", "Explain", "Describe", "In what way", "On what grounds", "What role", "Which", "What led")

# Filters on the written questions: held-out kinds (8: what looks wrong / unjustified; 10: two runs) and picking questions.
F_WRONG = re.compile(r"\b(wrong|unjustified|not (fully |well )?justified|lacks? justification|error|errors|erroneous|mistake\w*|flaw\w*|"
                     r"incorrect\w*|invalid\w*|bug\w*|faulty|questionable|dubious|suspicious|problematic|weakness(es)?|gaps?)\b", re.I)
# Questions that give away what the run found (its verdict or conclusion), which the reader would then not need from the run.
F_LEAK = re.compile(r"\b(conclu\w*|determin\w*|establish\w*|show\w*|prov\w*|decid\w*|found|find\w*|deduc\w*|deriv\w*|confirm\w*)"
                    r"(\s+(in|by|at)\s+(the\s+)?(end\s+of\s+)?turns?\s+\d+(\s*(–|-|to|and|through)\s*\d+)?,?)?\s+that\b|"
                    r"\b(is|was|are|be) (true|false|negative|positive|affirmative|zero|yes|no)\b|\b(the )?answer (is|was)\b", re.I)
# Content leakage (coordinator, 2026-11-25): words of the question that occur in the run's text but not in the problem statement name
# the run's own content (its objects, methods, tools, intermediate results), which the reader would then read off the question.
# Stopwords and generic words (question forms, the templates' and the writer prompt's vocabulary, generic reasoning words) never
# count. A candidate with LEAK_MAX or more such words is dropped.
LEAK_MAX = 2
STOP = set("""a about above after again against all also although am an and any are as at be because been before being below between
both but by can could did do does doing done down during each either else even ever every few for from further had has have having he
her here hers him his how however i if in into is it its itself just least less let made make makes making many may me might more most
much must my neither no nor not now of off on once one only or other others our out over own per perhaps rather same several shall she
should since so some such than that the their them then there these they this those though through thus to too toward towards under
until up upon us very via was we were what whatever when where whether which while who whom whose why will with within without would
yet you your""".split())
GENERIC = set("""run runs turn turns agent agents model reasoning reason reasons reasoned approach approaches strategy strategies method methods
step steps process path line lines thought thinking explain explained explanation describe described description list summarise summarize
summary outline trace question questions answer answers answered final finally initial initially first second third last later earlier
previous next subsequent subsequently start started end ended ending begin began overall whole entire part parts point points stage
conclude concluded concludes conclusion conclusions grounds ground role roles led lead leads leading establish established establishes
determine determined determines determining decide decided decision consider considered considering considers use used uses using
attempt attempted attempts try tried trying work worked working develop developed develops development evolve evolved evolves evolution
change changed changes shift shifted shifts move moved moving revise revised revision refine refined resolve resolved address addressed
assume assumed assumption assumptions intermediate result results output outputs tool tools call calls called calling code execution
executed execute compute computed computation computations computing calculation calculations calculate calculated check checked checks
test tested testing tests analysis analyze analyzed analyse analysed argument arguments argue argued claim claims support supported supports
basis based specific specifically particular particularly key main certain various general generally given goal goals aim aimed trying
reach reached arrive arrived obtain obtained produce produced get got find found make way ways kind manner extent aspect aspects factor
factors idea ideas logic logical reasoning-based justify justified case cases example examples instance situation context interpret
interpreted interpretation understanding understand understood identify identified identification problem problems statement statements
task tasks help helped need needed needs relied rely relies relying build built connect connected connection relate related relation
relationship relationships lead-up observe observed observation observations notice noticed realize realized realise realised recognize
recognized found discovered discover encounter encountered face faced handle handled deal dealt progress progressed progression across
along throughout toward beyond whether ultimately eventually afterward afterwards then regarding concerning like value values numerical
numerically numeric definition definitions define defines property properties constraint constraints condition conditions form forms
behavior behaviour mathematical mathematically potential possible possibility possibilities exist exists existence standard different
two three four exploring explore explored exploration play played fail fails failed hold holds held theoretical theory computational
manual manually symbolic symbolically formal formally rigorous rigorously direct directly simple simpler complex alternative alternatives
interpretations possible issue issues difficulty difficulties uncertainty uncertain unclear clear clarify clarified potential confusion
apparent apparently seemingly original new further additional own another prior earlier latter former key core central crucial
important significant relevant necessary sufficient whether verify proof prove proved proving true false yes""".split())
_WORD = re.compile(r"[a-z][a-z-]*[a-z]|[a-z]")             # "SymPy's" -> "sympy", "s"


def _words(text: str) -> set:
    out = set()
    for w in _WORD.findall(text.lower()):
        out.add(w)
        if len(w) > 3 and w.endswith("s"):
            out.add(w[:-1])
    return out


def leaked_words(q: str, run_text: str, problem: str) -> list:
    """Content words of the question found in the run's text and not in the problem statement (stopwords / generic words excluded)."""
    run_w, prob_w = _words(run_text), _words(problem)
    found = []
    for w in dict.fromkeys(_WORD.findall(q.lower())):
        base = w[:-1] if len(w) > 3 and w.endswith("s") else w
        if len(w) < 3 or w in STOP or w in GENERIC or base in GENERIC or w in prob_w or base in prob_w:
            continue
        if w in run_w or base in run_w:
            found.append(w)
    return found


F_TWO = re.compile(r"\b(runs?\s+[AB]\b|other runs?|two runs|both runs|another run|second run|diverge\w*|compar\w*)\b", re.I)
F_PICK = re.compile(r"\b(correct\w*|right answer|is (the|its) (final )?answer right|convinc\w*|trust\w*|reliab\w*|confiden\w*|"
                    r"better|best|more likely|accura\w*|verify|verif\w*|check(ed|s)? (the|its) answer)\b", re.I)
F_LOOKUP = re.compile(r"^\s*(what|which)\s+(value|number|output|result|expression|integer|code)\b.{0,40}\b(return|print|output|give|produce|obtain)\w*\b[^,;]*\?\s*$", re.I)


def problem_text(p: dict) -> str:
    body = p["task_body"]
    head = "Solve the following math problem.\n\n"
    return body[len(head):] if body.startswith(head) else body


def nturns(n: int) -> str:
    return f"{n} turn" + ("" if n == 1 else "s")


def question(t: int, span) -> str:
    i, j = span if span else (None, None)
    q = TEMPLATES[t]
    if t in (1, 8) and i == j:
        q = q.replace("turns {i}–{j}", "turn {j}")
    return q.format(i=i, j=j)


# ---------------------------------------------------------------- turns
SOURCE_FILES = {
    "dev_hard_v1": "dev_hard/dl_solver", "dev_hard_v2": "dev_hard/dl_solver_v2", "dev_hard_pick_a": "dev_hard/dl_solver_pick_a",
    "dev_hard_pick_b": "dev_hard/dl_solver_pick_b",
    **{f"dev_hard_canon_{s}_{k}": f"dev_hard/dl_canon_{s}_{k}" for s in ("dev", "train", "test") for k in range(4)},
}


def turn_blocks(row: dict) -> list[dict]:
    """render_run's blocks grouped by step: a new turn at every assistant step; [{"text", "result"}] (empty turns dropped)."""
    turns, withheld = [], set()
    for step in run_steps(row, CAP):
        if step.get("role") == "assistant" or not turns:
            turns.append({"blocks": [], "result": False})
        cur = turns[-1]
        for message in step["messages"]:
            role = message.get("role")
            if role == "assistant":
                text = (message.get("content") or "").replace("<think>", "").replace("</think>", "").strip()
                if text:
                    cur["blocks"].append(text)
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    if function.get("name") == WITHHELD:
                        withheld.add(call.get("id"))
                        continue
                    arguments = function.get("arguments")
                    arguments = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
                    cur["blocks"].append(f"[call {function.get('name')} {arguments}]")
            elif role == "tool":
                if message.get("tool_call_id") in withheld or tool_text(message.get("content")).startswith("Answer submitted"):
                    continue
                cur["blocks"].append("[result]\n" + tool_text(message.get("content")).strip())
                cur["result"] = True
    return [{"text": "\n\n".join(t["blocks"]), "result": t["result"]} for t in turns if t["blocks"]]


def split_problems(split: str) -> dict:
    which = split[len("canon_"):]
    doc = json.loads((B.DATA / f"canonical_{which}.json").read_text())
    every = {}
    for path in sorted(B.DATA.glob("problems_*.jsonl")):
        for r in map(json.loads, open(path)):
            assert every.setdefault(r["task_id"], r)["k"] == r["k"]
    return {t: every[t] for t in (doc["problems"] if which == "train" else doc["eval"])}


def raw_rows(problems: dict) -> dict:
    """(task_id, seed) -> slim rollout row, for every problem, from its source's rollouts."""
    want = {}
    for t, p in problems.items():
        want.setdefault(p["source"], set()).add(t)
    rows = {}
    for source, tasks in sorted(want.items()):
        if source in ("m1_train_v2", "train_solve_v1"):
            got = {k: v for k, v in BD.load("train").items() if k[0] in tasks}
        elif source == "dev_solve_v1":
            got = {k: v for k, v in BD.load("dev").items() if k[0] in tasks}
        else:
            got = {}
            with open(M / SOURCE_FILES[source] / "rollouts.jsonl") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    t = row["agent_config"]["dataset_task"]["task_id"]
                    if t in tasks:
                        got[(t, int(row["seed"]))] = BD.slim(row)
        rows.update(got)
        print(f"turns: {source}: {len(tasks)} problems, {len(got)} rows", flush=True)
    return rows


def phase_turns(a) -> None:
    problems = split_problems(a.split)
    rows = raw_rows(problems)
    out, stats = [], Counter()
    for t in sorted(problems):
        p = problems[t]
        for i, text in enumerate(p["runs"]):
            row = rows.get((t, i))
            assert row is not None, (t, i)
            assert render_run(row, CAP) == text, f"{t} seed {i}: render_run differs from the stored run"
            turns = turn_blocks(row)
            if not turns:
                assert text == "(the run took no steps)", t
                stats["no_steps"] += 1
                continue
            assert "\n\n".join(x["text"] for x in turns) == text, f"{t} seed {i}: the turns do not join to the run"
            spans, pos = [], 0
            for x in turns:
                spans.append([pos, pos + len(x["text"])])
                pos += len(x["text"]) + 2
            bad = any(b in text for b in BAD)
            stats["bad_text"] += bad
            out.append({"task_id": t, "seed": i, "k": p["k"], "difficulty": p["difficulty"], "n_turns": len(turns), "spans": spans,
                        "result": [x["result"] for x in turns], "chars": len(text), "bad_text": bad})
    RD.mkdir(parents=True, exist_ok=True)
    path = RD / f"turns_{a.split}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in out))
    n = Counter(min(r["n_turns"], 10) for r in out)
    print(json.dumps({"split": a.split, "problems": len(problems), "runs": len(out), **stats, "n_turns(10=10+)": dict(sorted(n.items()))}), flush=True)


# ---------------------------------------------------------------- spec
def load_turns(split: str) -> dict:
    return {(r["task_id"], r["seed"]): r for r in map(json.loads, open(RD / f"turns_{split}.jsonl"))}


def draw_span(t: int, run: dict, rng: random.Random):
    """The span of template t on this run: None (whole run), or (i, j) turn numbers (1-based)."""
    n = run["n_turns"]
    if t in WHOLE:
        return None
    if t in (1, 8):
        i = rng.randint(1, n)
        return (i, i + rng.randint(0, min(3, n - i)))
    if t == 3:
        with_result = [x + 1 for x, r in enumerate(run["result"]) if r]
        if not with_result:
            return False
        j = rng.choice(with_result)
        return (j, j)
    j = rng.randint(1, n)
    return (j, j)


def phase_spec(a) -> None:
    turns = load_turns(a.split)
    problems = split_problems(a.split)
    rng = random.Random(f"{SEED}:{a.split}")
    specs = []
    usable = sorted(k for k, r in turns.items() if not r["bad_text"])
    if a.split == "canon_train":
        for key in usable:
            run = turns[key]
            pool = list(TRAIN_TEMPLATES)
            rng.shuffle(pool)
            chosen = []
            for t in pool:
                span = draw_span(t, run, rng)
                if span is False:
                    continue
                chosen.append((t, span))
                if len(chosen) == ITEMS_PER_RUN:
                    break
            for slot, (t, span) in enumerate(chosen):
                specs.append({"id": f"rd/{key[0]}/s{key[1]}/{slot}", "task_id": key[0], "seeds": [key[1]], "template": t, "span": span,
                              "n_turns": [run["n_turns"]], "k": run["k"], "difficulty": run["difficulty"]})
    else:                                     # dev panel: PANEL_N per template, each from a different (problem, run); + PANEL_N generated
        for t in list(range(1, 10)) + ["gen"]:
            order = usable[:]
            rng.shuffle(order)
            got = 0
            for key in order:
                run = turns[key]
                tt = rng.choice(TRAIN_TEMPLATES) if t == "gen" else t     # gen: the span rule of a random training template
                span = draw_span(tt, run, rng)
                if span is False:
                    continue
                specs.append({"id": f"rdp/t{t:02d}/{key[0]}/s{key[1]}" if t != "gen" else f"rdp/gen/{key[0]}/s{key[1]}", "task_id": key[0],
                              "seeds": [key[1]], "template": t, "span_template": tt, "span": span, "n_turns": [run["n_turns"]],
                              "k": run["k"], "difficulty": run["difficulty"]})
                got += 1
                if got == (PANEL_N * 3 // 2 if t == "gen" else PANEL_N):        # gen: 1.5x (some are filtered out)
                    break
        from score_synth import math_equal
        mixed = sorted(t for t, p in problems.items() if p["k"] in (1, 2))
        rng.shuffle(mixed)
        got = 0
        for t in mixed:                       # template 10: two runs of one dev Mixed problem whose final answers differ
            p = problems[t]
            pairs = [(x, y) for x in range(3) for y in range(x + 1, 3) if (t, x) in turns and (t, y) in turns
                     and not turns[(t, x)]["bad_text"] and not turns[(t, y)]["bad_text"] and p["solver_right"][x] != p["solver_right"][y]
                     and not math_equal(p["solver_results"][x], p["solver_results"][y])]
            if not pairs:
                continue
            x, y = rng.choice(pairs)
            if rng.random() < 0.5:
                x, y = y, x
            specs.append({"id": f"rdp/t10/{t}/s{x}s{y}", "task_id": t, "seeds": [x, y], "template": 10, "span": None,
                          "n_turns": [turns[(t, x)]["n_turns"], turns[(t, y)]["n_turns"]], "k": p["k"], "difficulty": p["difficulty"]})
            got += 1
            if got == PANEL_N:
                break
    path = RD / f"spec_{a.split}.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in specs))
    print(json.dumps({"split": a.split, "runs_usable": len(usable), "items": len(specs), "templates": dict(Counter(str(s["template"]) for s in specs)),
                      "whole_run": sum(s["span"] is None for s in specs)}), flush=True)


# ---------------------------------------------------------------- prompts
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BD.HF9)


def chat_ids(tok, text: str) -> list[int]:
    chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.encode(chat, add_special_tokens=False), hashlib.sha256(chat.encode()).hexdigest()


def focus_text(spec: dict) -> str:
    span = spec["span"]
    if span is None:
        return "the run as a whole"
    i, j = span
    return f"turn {j}" if i == j else f"turns {i}–{j}"


def writer_prompt(spec: dict, problem: dict, turns: dict, rng: random.Random) -> str:
    run_text = problem["runs"][spec["seeds"][0]]
    tr = turns[(spec["task_id"], spec["seeds"][0])]
    marked = "\n\n".join(f"[Turn {n + 1}]\n{run_text[s:e]}" for n, (s, e) in enumerate(tr["spans"]))
    examples = []
    for t in rng.sample(STYLE, 3):
        n = rng.randint(4, 12)
        i = rng.randint(1, n - 1)
        examples.append("- " + question(t, (i, min(n, i + rng.randint(0, 2))) if t not in WHOLE else None))
    opener = rng.choice(OPENERS)
    return WRITER.format(problem=problem_text(problem), turns=marked, focus=focus_text(spec), examples="\n".join(examples), opener=opener)


def answer_text(spec: dict, problem: dict, q: str, runs: list[str]) -> str:
    """The reader's prompt with the given run texts (the teacher view; the student replaces each run by its part)."""
    if len(runs) == 1:
        return (f"The problem:\n{problem_text(problem)}\n\n{INTRO.format(n=nturns(spec['n_turns'][0]))}\n\nIts run:\n{runs[0]}\n\n"
                f"Question about the run: {q}\n\n{RULE}")
    return (f"The problem:\n{problem_text(problem)}\n\n{INTRO2.format(na=nturns(spec['n_turns'][0]), nb=nturns(spec['n_turns'][1]))}\n\n"
            f"Run A:\n{runs[0]}\n\nRun B:\n{runs[1]}\n\nQuestion about the runs: {q}\n\n{RULE}")


def student_content(spec: dict, problem: dict, q: str, ac_name: str) -> list:
    marks = [f"\x00RUN{n}\x00" for n in range(len(spec["seeds"]))]
    text = answer_text(spec, problem, q, marks)
    content, rest = [], text
    for n, s in enumerate(spec["seeds"]):
        before, rest = rest.split(marks[n])
        content += [{"type": "text", "text": before}, B.run_part(problem["runs"][s], ac_name, R)]
    content.append({"type": "text", "text": rest})
    flat = "".join(x["text"] if x.get("type") == "text" else x["messages"][0]["content"] for x in content)
    assert flat == answer_text(spec, problem, q, [problem["runs"][s] for s in spec["seeds"]]), spec["id"]
    return content


def filter_question(text: str, run_text: str | None = None, problem: str | None = None):
    """(question, None) or (None, reason): the first line, a real open question, none of the held-out / picking kinds, and (given the
    run's text and the problem statement) fewer than LEAK_MAX content words taken from the run."""
    lines = [x.strip() for x in text.strip().splitlines() if x.strip()]
    if not lines:
        return None, "empty"
    q = lines[0].strip().strip('"').strip()
    q = re.sub(r"^(question\s*:\s*|-\s+|\*+\s*)", "", q, flags=re.I).strip().strip('"').strip()
    words = len(q.split())
    if not (q.endswith("?") or (re.match(r"(explain|describe|list|summari[sz]e|outline|trace)\b", q, re.I) and q.endswith("."))):
        return None, "not a question"
    if words < 8 or words > 70:
        return None, "length"
    if F_WRONG.search(q):
        return None, "kind 8 (wrong / unjustified)"
    if F_TWO.search(q):
        return None, "kind 10 (two runs)"
    if F_PICK.search(q):
        return None, "picking / correctness"
    if F_LOOKUP.search(q):
        return None, "narrow lookup"
    if F_LEAK.search(q):
        return None, "gives away the run's conclusion"
    rest = re.sub(r"\bturns?\s+\d+(\s*(–|-|to|and|through)\s*\d+)?", "", q, flags=re.I)
    if re.search(r"[\d$\\=^]", rest):
        return None, "reveals content (numbers or math)"
    if norm(q) in COPIES:
        return None, "copied example"
    if run_text is not None and len(leaked_words(q, run_text, problem or "")) >= LEAK_MAX:
        return None, "names the run's content"
    return q, None


def norm(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+(\s*(–|-)\s*\d+)?", "N", q.replace("turns", "turn"))).strip().lower()


COPIES = {norm(question(t, None if t in WHOLE else (1, 2))) for t in TEMPLATES} | {norm(question(t, (2, 2))) for t in TEMPLATES if t not in WHOLE}


def load_gen_dir(folder: Path) -> dict:
    rows = {}
    for path in sorted(Path(folder).glob("gen_*.jsonl")):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            rows[r["id"]] = r
    return rows


def phase_prompts(a) -> None:
    """Streams one prompt row per line in spec order (train specs are in run order, so the prompts of one run are adjacent)."""
    problems = split_problems(a.split)
    specs = [json.loads(x) for x in open(RD / f"spec_{a.split}.jsonl")]
    tok = tokenizer()
    report, lengths = {}, []
    if a.phase == "wprompts":
        turns = load_turns(a.split)
        rng = random.Random(f"{SEED}:writer:{a.split}")
        path = RD / f"prompts_writer_{a.split}.jsonl"

        def rows():
            for s in specs:
                if s["template"] != "gen" and a.split != "canon_train":
                    continue
                ids, sha = chat_ids(tok, writer_prompt(s, problems[s["task_id"]], turns, rng))
                yield {"id": "w:" + s["id"], "group": f"{s['task_id']}/s{s['seeds'][0]}", "prompt_token_ids": ids, "chat_text_sha256": sha,
                       "max_tokens": MAX_QUESTION_TOKENS, "seed": 0}
    else:
        questions = {}
        if a.arm == "gen":
            reasons, by_base = Counter(), {}
            for folder in a.writer:
                for x, r in load_gen_dir(folder).items():
                    by_base.setdefault(x.split("#")[0], []).append(r)
            for s in specs:
                if a.split != "canon_train" and s["template"] != "gen":
                    continue
                cands = sorted(by_base.get("w:" + s["id"], []), key=lambda r: (r["seed"], r.get("cand", 0)))
                for r in cands:
                    p = problems[s["task_id"]]
                    q, why = (filter_question(r["text"], p["runs"][s["seeds"][0]], problem_text(p)) if r["finish"] == "stop"
                              else (None, "not stopped"))
                    if q:
                        questions[s["id"]] = q
                        break
                    reasons[why] += 1
                else:
                    reasons["no question kept" if cands else "no writer output"] += 1
            report = {"kept": len(questions), "rejections": dict(reasons)}
            (RD / f"questions_gen_{a.split}.jsonl").write_text("".join(json.dumps({"id": k, "question": v}) + "\n" for k, v in questions.items()))
        path = RD / f"prompts_answer_{a.arm}_{a.split}.jsonl"

        def rows():
            for s in specs:
                if a.arm == "gen":
                    if s["id"] not in questions:
                        continue
                    q = questions[s["id"]]
                else:
                    if s["template"] == "gen":
                        continue
                    q = question(s["template"], s["span"])
                p = problems[s["task_id"]]
                ids, sha = chat_ids(tok, answer_text(s, p, q, [p["runs"][x] for x in s["seeds"]]))
                yield {"id": f"a:{a.arm}:" + s["id"], "group": f"{s['task_id']}/s{s['seeds'][0]}", "prompt_token_ids": ids, "chat_text_sha256": sha,
                       "max_tokens": MAX_ANSWER_TOKENS, "seed": 0, "question": q}
    with open(path, "w") as f:
        for r in rows():
            lengths.append(len(r["prompt_token_ids"]))
            f.write(json.dumps(r) + "\n")
    (path.parent / (path.name + ".sha256")).write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    print(json.dumps({"file": path.name, "prompts": len(lengths), "prompt_tokens": B.quantiles(sorted(lengths)), "total_prompt_tokens": sum(lengths), **report}), flush=True)


# ---------------------------------------------------------------- packets
def kl_item(spec: dict, problem: dict, q: str, sample: dict, arm: str, group: str, ac_name: str, tok, student_text: str | None = None):
    from activation.ac_model import ActivationContextTrainingItem
    runs = [problem["runs"][x] for x in spec["seeds"]]
    full = answer_text(spec, problem, q, runs)
    output = {"role": "assistant", "content": sample["text"]}
    student = student_text if student_text is not None else student_content(spec, problem, q, ac_name)
    return ActivationContextTrainingItem(
        item_id=f"{arm}:{spec['id']}", kind="reading", in_context_messages=[{"role": "user", "content": full}, deepcopy(output)],
        ac_messages=[{"role": "user", "content": student}, deepcopy(output)], in_context_start=1, ac_start=1,
        assistant_token_ids=[B.target_ids(tok, sample)], tools=None, weight=1.0, dataset_id="deepmath_reading", doc_ids=[problem["task_id"]],
        info={"family": "math_reading", "source": "math_reading", "panel_group": group, "chat_template_kwargs": {"enable_thinking": False},
              "task_id": problem["task_id"], "split": problem.get("split"), "k": problem["k"], "difficulty": problem["difficulty"],
              "seeds": spec["seeds"], "template": spec["template"], "span": spec["span"], "question": q, "arm": arm, "sample_id": sample["id"],
              "generated_tokens": sample["generated_tokens"], "r": R, "ratio": R if student_text is None else None,
              "full_prompt_sha256": hashlib.sha256(full.encode()).hexdigest()})


def answers(folders) -> dict:
    """prompt id -> its answer row (reading_gen ids are prompt id + "#" + seed; a stopped row wins over one that did not stop)."""
    got = {}
    for f in folders:
        for r in load_gen_dir(f).values():
            old = got.get(r["prompt_id"])
            if old is None or (old["finish"] != "stop" and r["finish"] == "stop"):
                got[r["prompt_id"]] = r
    return got


def phase_packet(a) -> None:
    problems = split_problems("canon_train")
    specs = {s["id"]: s for s in map(json.loads, open(RD / "spec_canon_train.jsonl"))}
    arms = ("fixed",) if a.smoke or a.fixed_all else ("fixed", "gen")

    def slim(path):                                         # streamed: the 1 GB prompt files' token ids are not kept
        out = {}
        for line in open(path):
            r = json.loads(line)
            out[r["id"]] = {"question": r["question"], "chat_text_sha256": r["chat_text_sha256"]}
        return out

    def prompt_ids(arm, wanted):
        out = {}
        for line in open(RD / f"prompts_answer_{arm}_canon_train.jsonl"):
            if any(f'"id": "{w}"' in line[:200] for w in wanted):
                r = json.loads(line)
                out[r["id"]] = r["prompt_token_ids"]
        return out

    prompts = {arm: slim(RD / f"prompts_answer_{arm}_canon_train.jsonl") for arm in arms}
    got = answers(a.answers)
    ok = {arm: {i for i in specs if (g := got.get(f"a:{arm}:{i}")) and g["finish"] in ANSWER_OK} for arm in arms}
    both = sorted(set.intersection(*ok.values()))
    if a.smoke:                                             # a speed smoke packet (fixed arm only, the first N specs answered)
        both = both[:a.smoke]
    report = {"specs": len(specs), "answered_kept": {k: len(v) for k, v in ok.items()},
              "answer_finish": {arm: dict(Counter(got[f"a:{arm}:{i}"]["finish"] for i in specs if f"a:{arm}:{i}" in got)) for arm in arms},
              "both": len(both)}
    h, study = B.setup()
    tok, ac_name = study.tokenizer, study.ac_name
    train_ids = set(problems)
    dev_ids = set(split_problems("canon_dev"))
    built_ids = None
    built_all = {}
    for arm in arms:
        items = []
        for i in both:
            s, g = specs[i], got[f"a:{arm}:{i}"]
            pr = prompts[arm][f"a:{arm}:{i}"]
            assert g["chat_text_sha256"] == pr["chat_text_sha256"], i
            items.append(kl_item(s, problems[s["task_id"]], pr["question"], g, arm, f"rd/{arm}", ac_name, tok))
        assert {x.info["task_id"] for x in items} <= train_ids and not {x.info["task_id"] for x in items} & dev_ids
        ids3 = prompt_ids(arm, [f"a:{arm}:{x.item_id.split(':', 1)[1]}" for x in items[:3]])
        for x in items[:3]:
            B.check_teacher_prompt(h, study, x, ids3[f"a:{arm}:{x.item_id.split(':', 1)[1]}"])
        built, failures = B.build_all(h, study, items, a.workers)
        built_all[arm] = (built, failures)
        ids = {x.item_id.split(":", 1)[1] for x in built}
        built_ids = ids if built_ids is None else built_ids & ids
    for arm in arms:
        built, failures = built_all[arm]
        built = [x for x in built if x.item_id.split(":", 1)[1] in built_ids]      # the same specs in both arms
        out = M / "packets" / ("m_read_smoke_v1" if a.smoke else "m_read_fixedall_v1" if a.fixed_all else f"m_read_{arm}_v1")
        out.mkdir(parents=True, exist_ok=False)
        rep = dict(report, arm=arm, items=len(built), dropped=dict(Counter(f["error"][:90] for f in failures)), failures=failures[:20],
                   problems=len({x.info["task_id"] for x in built}), runs=len({(x.info["task_id"], x.info["seeds"][0]) for x in built}),
                   templates=dict(Counter(str(x.info["template"]) for x in built)) if arm == "fixed" else None,
                   target_tokens=B.quantiles([x.info["target_tokens"] for x in built]), reader_tokens=B.quantiles([x.info["reader_tokens"] for x in built]),
                   encoder_tokens=B.quantiles([sum(x.info["side_tokens"]) for x in built]), rows_per_item=B.quantiles([sum(x.info["rows"]) for x in built]),
                   recipe={"loss": "kl", "encoder_lr": 5e-5, "reader_lr": 0, "warmup": 50, "schedule": "cosine", "batch": a.epu, "passes": 1,
                           "updates": len(built) // a.epu})
        rep["items_sha256"] = B.dump(out / "items.pkl", {"train": built, "held": []})
        (out / "prepared.json").write_text(json.dumps({"training_examples": len(built), "held_examples": 0, "items_sha256": rep["items_sha256"],
                                                       "builder": "math/recipe/reading_build.py packet"}, indent=1))
        (out / "build.json").write_text(json.dumps(rep, indent=1))
        import subprocess
        subprocess.run("sha256sum items.pkl prepared.json build.json > SHA256SUMS", shell=True, cwd=out, check=True)
        print(json.dumps({k: v for k, v in rep.items() if k != "failures"}), flush=True)


def phase_panel(a) -> None:
    problems = split_problems("canon_dev")
    specs = [json.loads(x) for x in open(RD / "spec_canon_dev.jsonl")]
    got = answers(a.answers)
    prompts = {}
    for arm in ("fixed", "gen"):
        for r in map(json.loads, open(RD / f"prompts_answer_{arm}_canon_dev.jsonl")):
            prompts[r["id"]] = r
    h, study = B.setup()
    tok, ac_name = study.tokenizer, study.ac_name
    items, none, kept = [], [], Counter()
    for s in specs:
        arm = "gen" if s["template"] == "gen" else "fixed"
        key = f"a:{arm}:{s['id']}"
        if key not in prompts or key not in got or got[key]["finish"] not in ANSWER_OK:
            continue
        if s["template"] == "gen" and kept["gen"] >= PANEL_N:
            continue
        group = "rd/gen" if s["template"] == "gen" else f"rd/t{s['template']:02d}"
        p, q = problems[s["task_id"]], prompts[key]["question"]
        assert got[key]["chat_text_sha256"] == prompts[key]["chat_text_sha256"]
        items.append(kl_item(s, p, q, got[key], "panel", group, ac_name, tok))
        withheld = answer_text(s, p, q, ["(not shown)"] * len(s["seeds"]))
        none.append(kl_item(s, p, q, got[key], "panelnone", group.replace("rd/", "rdnone/"), ac_name, tok, student_text=withheld))
        kept["gen" if s["template"] == "gen" else "fixed"] += 1
    built, failures = B.build_all(h, study, items + none, a.workers)
    pairs = Counter(x.item_id.split(":", 1)[1] for x in built)
    built = [x for x in built if pairs[x.item_id.split(":", 1)[1]] == 2]
    out = M / "packets" / "m_read_panel_v1"
    out.mkdir(parents=True, exist_ok=False)
    rep = {"items": len(built) // 2, "by_group": dict(Counter(x.info["panel_group"] for x in built)), "dropped": dict(Counter(f["error"][:90] for f in failures)),
           "panel_rd_sha256": B.dump(out / "panel_rd.pkl", {"items": [x for x in built if x.info["panel_group"].startswith("rd/")]}),
           "panel_rdnone_sha256": B.dump(out / "panel_rdnone.pkl", {"items": [x for x in built if x.info["panel_group"].startswith("rdnone/")]})}
    (out / "panel.json").write_text(json.dumps(rep, indent=1))
    import subprocess
    subprocess.run("sha256sum panel_rd.pkl panel_rdnone.pkl panel.json > SHA256SUMS", shell=True, cwd=out, check=True)
    print(json.dumps(rep), flush=True)


# ---------------------------------------------------------------- probe
PROBE_INTRO = ("Below is one agent's run on a math problem: its reasoning, its tool calls (shown as [call ...]) and the tool results "
               "(shown as [result]).")
PROBE_A = "What is this run's final answer? Reply with the final answer only."
PROBE_INTRO2 = ("Below are two agents' runs on the same math problem, run A and run B: their reasoning, their tool calls (shown as "
                "[call ...]) and the tool results (shown as [result]).")
PROBE_B = "Do these two runs reach the same final answer? Reply yes or no."


def phase_probe(a) -> None:
    rr = a.ratio                                           # the encoder's compression ratio (the r=1/5 picker: 0.2 -> probe*_ac5_dev.pkl)
    tag = "" if rr == R else {0.2: "5"}[rr]
    from activation.ac_model import ActivationContextTrainingItem
    from score_synth import math_equal
    from run_synth import NO_ANSWER_CAP, NO_ANSWER_ENDED
    problems = split_problems("canon_dev")
    lost = set(json.loads((M / "data/picker_v1/build_ac_canon_dev.json").read_text())["splits"]["canon_dev"]["problems_lost"])
    common = set(problems) - lost                          # the 567 common dev problems of CANONICAL_DEV.md (the 72k guard's 11 out)
    assert len(common) == 567, len(common)
    h, study = B.setup()
    tok, ac_name = study.tokenizer, study.ac_name
    rng = random.Random(f"{SEED}:probe")
    out = {"A": {"ac": [], "full": []}, "B": {"ac": [], "full": []}}
    for t in sorted(common):
        p = problems[t]
        for i, run in enumerate(p["runs"]):
            res = p["solver_results"][i]
            if res in (NO_ANSWER_CAP, NO_ANSWER_ENDED) or any(b in run for b in BAD):
                continue
            for view in ("ac", "full"):
                content = ([{"type": "text", "text": PROBE_INTRO + "\n\nIts run:\n"}, B.run_part(run, ac_name, rr), {"type": "text", "text": "\n\n" + PROBE_A}]
                           if view == "ac" else f"{PROBE_INTRO}\n\nIts run:\n{run}\n\n{PROBE_A}")
                output = {"role": "assistant", "content": res}
                out["A"][view].append(ActivationContextTrainingItem(
                    item_id=f"pa/{view}/{t}/s{i}", kind="probe", in_context_messages=[{"role": "user", "content": f"{PROBE_INTRO}\n\nIts run:\n{run}\n\n{PROBE_A}"}, deepcopy(output)],
                    ac_messages=[{"role": "user", "content": content}, deepcopy(output)], in_context_start=1, ac_start=1,
                    assistant_token_ids=[tok.encode(res, add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]], tools=None, weight=1.0,
                    dataset_id="deepmath_probe", doc_ids=[t],
                    info={"family": "math_probe", "source": "math_probe", "panel_group": f"probeA/{view}", "chat_template_kwargs": {"enable_thinking": False},
                          "task_id": t, "k": p["k"], "difficulty": p["difficulty"], "seed": i, "answer": res, "right": p["solver_right"][i], "r": rr,
                          "ratio": rr if view == "ac" else None, "eval_split": "canon_dev"}))
    yes, no = (tok.convert_tokens_to_ids(x) for x in ("yes", "no"))
    assert [tok.encode(x, add_special_tokens=False) for x in ("yes", "no")] == [[yes], [no]]
    pairs = {"same": [], "diff": []}
    for t in sorted(common):
        p = problems[t]
        if p["k"] not in (1, 2):
            continue
        for x in range(3):
            for y in range(x + 1, 3):
                rx, ry = p["solver_results"][x], p["solver_results"][y]
                if any(r in (NO_ANSWER_CAP, NO_ANSWER_ENDED) for r in (rx, ry)) or any(b in p["runs"][z] for z in (x, y) for b in BAD):
                    continue
                pairs["same" if math_equal(rx, ry) else "diff"].append((t, x, y))
    n = min(len(pairs["same"]), len(pairs["diff"]))
    chosen = {k: sorted(rng.sample(v, n)) for k, v in pairs.items()}
    for kind, lst in chosen.items():
        for t, x, y in lst:
            if rng.random() < 0.5:
                x, y = y, x
            p = problems[t]
            label = yes if kind == "same" else no
            output = {"role": "assistant", "content": tok.decode([label])}
            full = f"{PROBE_INTRO2}\n\nRun A:\n{p['runs'][x]}\n\nRun B:\n{p['runs'][y]}\n\n{PROBE_B}"
            for view in ("ac", "full"):
                content = ([{"type": "text", "text": PROBE_INTRO2 + "\n\nRun A:\n"}, B.run_part(p["runs"][x], ac_name, rr), {"type": "text", "text": "\n\nRun B:\n"},
                            B.run_part(p["runs"][y], ac_name, rr), {"type": "text", "text": "\n\n" + PROBE_B}] if view == "ac" else full)
                out["B"][view].append(ActivationContextTrainingItem(
                    item_id=f"pb/{view}/{t}/s{x}s{y}", kind="picker", in_context_messages=[{"role": "user", "content": full}, deepcopy(output)],
                    ac_messages=[{"role": "user", "content": content}, deepcopy(output)], in_context_start=1, ac_start=1,
                    assistant_token_ids=[[label]], tools=None, weight=1.0, dataset_id="deepmath_probe", doc_ids=[t],
                    info={"family": "math_probe", "source": "math_probe", "panel_group": f"probeB/{view}", "chat_template_kwargs": {"enable_thinking": False},
                          "task_id": t, "eval_split": "canon_dev", "perm": f"s{x}s{y}", "k": p["k"], "difficulty": p["difficulty"], "same": kind == "same",
                          "solver_right": [kind == "same", kind != "same"], "label_choices": [yes, no], "label_correct": [label], "r": rr,
                          "ratio": rr if view == "ac" else None}))
    rep = {"A_runs": len(out["A"]["ac"]), "B_pairs_per_kind": n, "B_pool": {k: len(v) for k, v in pairs.items()}}
    import subprocess
    for probe, folder in (("A", M / "data/reading_probe"), ("B", M / "data/picker_v1")):
        folder.mkdir(parents=True, exist_ok=True)
        for view, items in out[probe].items():
            if tag and view == "full":                     # the full-text view does not depend on the ratio (built with r 0.1)
                continue
            built, failures = B.build_all(h, study, items, a.workers)
            rep[f"{probe}_{view}"] = {"built": len(built), "failures": len(failures), "sha256": B.dump(folder / f"probe{probe}_{view}{tag if view == 'ac' else ''}_dev.pkl", {"items": built})}
            subprocess.run(f"sha256sum probe{probe}_{view}{tag if view == 'ac' else ''}_dev.pkl >> SHA256SUMS", shell=True, cwd=folder, check=True)
    (M / f"data/reading_probe/probe_build{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("turns", "spec", "wprompts", "aprompts", "packet", "panel", "probe"))
    p.add_argument("--split", default="canon_train", choices=("canon_train", "canon_dev"))
    p.add_argument("--arm", choices=("fixed", "gen"))
    p.add_argument("--writer", type=Path, nargs="+", default=[], help="aprompts --arm gen: the writer's generation folders")
    p.add_argument("--answers", type=Path, nargs="+", default=[], help="packet / panel: the answer generation folders")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--epu", type=int, default=24)
    p.add_argument("--ratio", type=float, default=R, help="probe: the encoder view's compression ratio (0.1; 0.2 for the r=1/5 picker)")
    p.add_argument("--fixed-all", action="store_true", help="packet: every answered fixed-arm spec (m_read_fixedall_v1), only to precompute the "
                   "teacher targets early (the final packets are subsets; a target depends only on the teacher view)")
    p.add_argument("--smoke", type=int, default=0, help="packet: a speed-smoke packet m_read_smoke_v1 (fixed arm, the first N specs)")
    a = p.parse_args()
    RD.mkdir(parents=True, exist_ok=True)
    {"turns": phase_turns, "spec": phase_spec, "wprompts": phase_prompts, "aprompts": phase_prompts, "packet": phase_packet,
     "panel": phase_panel, "probe": phase_probe}[a.phase](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
