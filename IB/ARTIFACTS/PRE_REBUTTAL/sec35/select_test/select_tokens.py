"""Mean 9B input tokens on test1000 (2026-12-08, tokenizer only, no GPU) for the §3.1 x-positions, the way PAPER_CORPUS_RETRIEVAL_QA/figs/
tok_counts.py counted them on eval500 (text 2,396 / 11,996 / 24,351; AC 331 / 1,306 / 2,559), with the test rows' code (sec35 bundle):
  text     len(9B chat template(rq_common.READ over the passages), generation prompt, thinking off) = what text_lora_eval_hf.py feeds the 9B;
           plain k = hotpot_tasks_bm25e_v1 test1000 top200[:k]; 20I = hotpot_tasks_v2 test1000 top20; 100I / 200I = hotpot_tasks_kI_v2
           test1000_{100I,200I} top200[:k] (the rows test_table.py scores).
  AC       the AC eval's reader turn (sec45_common.task_items -> rq_common.build_items -> student_messages: question-first k/20 calls of 20,
           ac_name rag_poc, ratio 0.1): rows = sum over parts of clamp(ceil(0.1 x the part's 2B side tokens), 2, 4096)
           (ActivationContextModel.num_view_rows / side_token_count); total = the 9B's input with those rows (tokenize_with_parts,
           generation prompt, thinking off).
  select   (if the select files exist) the 9B input of select_read.py: READ over the selected passages, NO_PASSAGES when none.
Writes tokens_test1000.json next to this file.
    .venv/bin/python -I IB/ARTIFACTS/PRE_REBUTTAL/sec35/select_test/select_tokens.py
"""
import json, math, os, sys, tarfile, tempfile
from pathlib import Path

ROOT = Path("/home/ubuntu/activation_context")
DATA = ROOT / "IB/TMP/PRE_REBUTTAL/data"
CODE = ROOT / "IB/TMP/PRE_REBUTTAL/code/sec35_code_v6.tar.gz"      # = v5 for rq_kit, kit, activation (only text_lora_train.py differs)
SEL = ROOT / "IB/TMP/PRE_REBUTTAL/select_test/out/test1000"
HERE = Path(__file__).resolve().parent
os.environ["RQ_THINKING"] = "0"
_tmp = tempfile.mkdtemp()
with tarfile.open(CODE) as t:
    t.extractall(_tmp, members=[m for m in t.getmembers() if m.name.startswith(("rq_kit/", "activation/"))], filter="data")
sys.path.insert(0, str(Path(_tmp) / "rq_kit")); sys.path.insert(0, _tmp)
import rq_common as C  # noqa: E402
from activation.ac_model.ac_model_utils import tokenize_with_parts  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

assert not C.THINK
reader, side = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B"), AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
corpus = C.load_corpus(DATA / "hotpot_tasks_bm25e_v1")
rows = lambda p: [json.loads(l) for l in open(p) if l.strip()]
PLAIN = rows(DATA / "hotpot_tasks_bm25e_v1/test1000.jsonl")
SETS = {"plain_k20": (PLAIN, 20), "plain_k100": (PLAIN, 100), "plain_k200": (PLAIN, 200),
        "20I": (rows(DATA / "hotpot_tasks_v2/test1000.jsonl"), 20), "100I": (rows(DATA / "hotpot_tasks_kI_v2/test1000_100I.jsonl"), 100),
        "200I": (rows(DATA / "hotpot_tasks_kI_v2/test1000_200I.jsonl"), 200)}
ids = [r["id"] for r in PLAIN]
for name, (rs, _) in SETS.items():
    assert [r["id"] for r in rs] == ids, name


def passages(r, k):
    return [int(x) for x in (r["top20"] if "top20" in r else r["top200"][:k])]


def text_len(text):
    return len(reader.encode(reader.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=False), add_special_tokens=False))


def ac_len(r, k):
    ranking = passages(r, k)
    assert len(ranking) == k
    msgs = C.student_messages(corpus, r["question"], ranking, "rag_poc", 0.1, k // 20, 20, question_first=True)
    parts = [p for p in msgs[0]["content"] if p.get("type") == "activation_context"]
    assert len(parts) == k // 20
    nrows = [int(min(4096, max(2, math.ceil(0.1 * len(tokenize_with_parts(side, p["messages"], [], 0)[0]))))) for p in parts]
    return len(tokenize_with_parts(reader, msgs, nrows, 0, add_generation_prompt=True, chat_template_kwargs={"enable_thinking": False})[0]), sum(nrows)


mean = lambda xs: round(sum(xs) / len(xs), 1)
res = {"n": len(ids)}
for name, (rs, k) in SETS.items():
    t = [text_len(C.READ.format(passages=C.passages_block(corpus, passages(r, k)), question=r["question"])) for r in rs]
    a = [ac_len(r, k) for r in rs]
    res[name] = {"k": k, "text_tokens": mean(t), "ac_rows": mean([x[1] for x in a]), "ac_reader_tokens": mean([x[0] for x in a])}
    print(name, res[name], flush=True)
by_id = {r["id"]: r for r in PLAIN}
for k in (100, 200):
    p = SEL / f"test1000.sel{k}r.select.jsonl"
    if not p.exists():
        continue
    sel = rows(p)
    assert [s["id"] for s in sel] == ids, p
    chosen = [[int(i) for c in s["calls"] for i in c["selected"]] for s in sel]
    toks = [text_len((C.READ.format(passages=C.passages_block(corpus, ch), question=by_id[s["id"]]["question"]) if ch
                      else C.NO_PASSAGES.format(question=by_id[s["id"]]["question"]))) for s, ch in zip(sel, chosen)]
    calls = [c for s in sel for c in s["calls"]]
    res[f"select_k{k}"] = {"k": k, "reader_tokens": mean(toks), "selected_per_q": round(sum(map(len, chosen)) / len(sel), 2),
                           "none_selected_q": sum(1 for ch in chosen if not ch),
                           "both_golds_selected_pct": round(100 * sum(set(by_id[s["id"]]["golds"]) <= set(ch) for s, ch in zip(sel, chosen)) / len(sel), 1),
                           "selector_calls_per_q": round(len(calls) / len(sel), 2), "selector_prompt_tokens_mean": mean([c["prompt_tokens"] for c in calls]),
                           "selector_new_tokens_per_q": round(sum(c["new_tokens"] for c in calls) / len(sel), 1),
                           "selector_length_stops": sum(c["length_stop"] for c in calls)}
    print(f"select_k{k}", res[f"select_k{k}"], flush=True)
(HERE / "tokens_test1000.json").write_text(json.dumps(res, indent=1) + "\n")
