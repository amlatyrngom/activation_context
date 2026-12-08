"""Select -> text baseline, reader step (2026-12-08): the untuned Qwen3.5-9B reads the passages the 2B selected (select_phase.py), as text.

text_lora_eval_hf.py unchanged (the untuned text row's path: --base, HF greedy, left-padded batch 8, cap 1024, thinking off,
rq_common.READ, strict "Final answer:" parse, rq_common.score), with only the reader's passage list swapped before main() runs (as
jobs/ref_view_eval.py swaps it for the reference lines):
  passages  the selected corpus indexes of every call, in call order and, within a call, in the order named (the original
            rq_select_eval2.reader_text), numbered from 1 by passages_block;
  none      a question whose calls selected nothing reads rq_common.NO_PASSAGES (the original's rule; the no-context row's prompt).
  python select_read.py SELECT_JSONL --data DIR --split test1000 --base --max-new 1024 --batch 8 --out OUT.jsonl [--limit 50]
  (needs $C/text_lora, $C/kit, $C/rq_kit on PYTHONPATH, RQ_KIT=$C/rq_kit, TEXT_MODEL_ID=Qwen/Qwen3.5-9B, RQ_THINKING=0)
"""
import json
import sys

SELECT_FILE = sys.argv.pop(1)
import text_lora_eval_hf as M  # noqa: E402

CHOSEN = {r["id"]: [int(i) for c in r["calls"] for i in c["selected"]] for r in map(json.loads, open(SELECT_FILE))}
READ, NO_PASSAGES = str(M.C.READ), M.C.NO_PASSAGES


class _Read(str):
    """C.READ for a non-empty passage block, C.NO_PASSAGES for an empty one (text_lora_eval_hf calls C.READ.format(passages=, question=))."""
    def format(self, *, passages, question):
        return (READ if passages else NO_PASSAGES).format(passages=passages, question=question)


M.row_passages = lambda r: CHOSEN[r["id"]]          # KeyError for a question the selector did not cover
M.C.READ = _Read(READ)
M.main()
