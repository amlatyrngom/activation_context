# Compaction speed, final recipe (dev-206, one run at a time)

Measured 2026-11-26 on one NVIDIA RTX PRO 6000 Blackwell Server Edition (EC2 spot node mR2, agents per GPU 1, so no encode or write overlaps another run): the first 30 prefixes of dev-206 (`prefixes_dev9_206`, 9B-written), seed 2, tag `d206time_v1`, the paper's 50k-budget command (`dev75_node.sh run`: --budget 50000 --trajectory-cap 90000 --max-model-len 100000, fp8 KV). AC runs stop after 1 turn (--max-turns 1); only the encoder pass is timed.

| Compaction | Reader frozen? | Seconds per compaction, mean [95 % CI] | Runs | Notes |
|---|---|---|---|---|
| Text summary write (untuned 9B, uncapped), `compact_seconds` | yes (untuned) | 6.16 [5.92, 6.40] | 30 | mean 388 output tokens, 20,828 prompt tokens |
| AC encode, `S2_ce_r10_c20_s012` at 1/10 (`ac_2000`, hidden residuals), `ac_encode_seconds` | yes | 1.94 [1.09, 3.63] | 30 | mean 2,000 rows from 20,628 encoder tokens |
| AC encode, same runs without the first encode (cold start) | yes | 1.09 [1.09, 1.10] | 29 | first encode of the process 26.37 s; the others 1.06–1.16 s |

**Ratio (text / AC): 3.2× [1.7, 5.8]** with every encode; **5.6× [5.4, 5.8]** without the cold-start encode (bootstrap, the two samples resampled independently). The text writes have no cold start (vLLM warms up before the first request; no outlier among the 30).

Paper (tag `pc_timing_v1`, frozen-100 set, old rows-only H8a pair, 30k budget): text 7.42 s [6.9, 7.9] (30 runs), AC 1.34 s [1.2, 1.5] (90 encodes over 3 sizes), 5.5×.

