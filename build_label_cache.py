#!/usr/bin/env python3
"""build_label_cache.py - persist the query intent/sentiment labels the router needs (Step 3 prep).

Why this script exists
----------------------
Every harness step classifies the query (``classify_query``: type/urgency/topic/complexity)
and infers its emotional state (``infer_emotional_state``). Both are LLM calls that depend
ONLY on the query text. ``run_r4_online.py`` computed each once per run and kept it in
memory; it was never saved. To run E2/E4 fully offline we persist them once here.

Protocol fidelity
-----------------
Each label is a single LLM draw per query, exactly as in ``run_r4_online.py`` (draw 0 is the
canonical label used by the offline harness). Because the labelling calls run at temperature
0.7, we also store four further independent draws per query (draws 1-4). They are NOT used
by default; they let us (a) report how stable the labels are and (b) re-run E2/E4 under each
alternative label set as a cheap check on labelling stochasticity.

Cost: 22 queries x 2 functions x 5 draws = 220 short calls (max_tokens 512, tiny prompts),
well under one US cent; ~1-3 minutes with 8 workers.

Usage (on your Mac, from this folder)
-------------------------------------
    conda activate ai_env
    python build_label_cache.py
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)                      # sen_pipeline resolves output paths from the cwd
sys.path.insert(0, str(HERE))

import run_r1r2_online  # noqa: E402,F401  (loads .env into the environment)
import sen_pipeline as sp  # noqa: E402
import r3_saturation as r3  # noqa: E402

N_DRAWS = 5
CK_NAME = "query_label_cache"


def label_once(query: str):
    """Draw one (classification, sentiment) label pair for a query.

    Parameters
    ----------
    query : str
        Query text.

    Returns
    -------
    tuple[QueryClassification, SentimentResult]
        One independent draw of each label (each function falls back to its documented
        default on an LLM failure; fallbacks are flagged via ``used_fallback``).
    """
    return sp.classify_query(query), sp.infer_emotional_state(query)


def main() -> None:
    """Draw N_DRAWS label pairs per query, save them, and print a stability summary."""
    sp.bootstrap(with_llm_client=True, verbose=False)
    queries = [q[1] for q in r3._R3_QUERY_BANK]          # all 22 (base bank is a subset)
    jobs = [(q, d) for q in queries for d in range(N_DRAWS)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda j: label_once(j[0]), jobs))

    classify = {q: [None] * N_DRAWS for q in queries}
    sentiment = {q: [None] * N_DRAWS for q in queries}
    for (q, d), (c, s) in zip(jobs, results):
        classify[q][d], sentiment[q][d] = c, s

    n_fb = sum(c.used_fallback for c, _ in results) + sum(s.used_fallback for _, s in results)
    if n_fb > 0.2 * 2 * len(jobs):
        sys.exit(f"{n_fb} of {2 * len(jobs)} labels fell back to defaults - likely a network/key problem. "
                 "Nothing saved; fix the connection and re-run.")
    sp.save_checkpoint(CK_NAME, {"classify": classify, "sentiment": sentiment, "n_draws": N_DRAWS},
                       label=f"{len(queries)} queries x {N_DRAWS} draws (draw 0 canonical)")

    print(f"Saved {CK_NAME}: {len(queries)} queries x {N_DRAWS} draws. Fallback labels: {n_fb}.")
    print("Stability (share of the 5 draws agreeing with draw 0):")
    agree_t = agree_s = 0
    for q in queries:
        t0, e0 = classify[q][0].query_type, sentiment[q][0].emotional_state
        at = sum(c.query_type == t0 for c in classify[q]) / N_DRAWS
        ae = sum(s.emotional_state == e0 for s in sentiment[q]) / N_DRAWS
        agree_t += at; agree_s += ae
        print(f"  type {t0.value:18s} {at:.0%} | emotion {e0.value:9s} {ae:.0%} | {q[:55]}")
    print(f"Mean agreement - query type: {agree_t / len(queries):.0%}, emotion: {agree_s / len(queries):.0%}")
    print(f"Draw-0 type mix: {Counter(classify[q][0].query_type.value for q in queries)}")


if __name__ == "__main__":
    main()
