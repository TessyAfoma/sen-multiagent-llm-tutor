#!/usr/bin/env python3
"""
Scale-sensitivity run for Experiment E2 (Section 3.4 of the paper).

What it does
------------
Trains the Q-learning router and the heuristic baseline for 350 episodes per
learner type (1,050 episodes per condition, seven times the 150-episode main
run) and reports how many state-action cells pass the confidence gate. This
tests whether the E2 null result is simply an effect of too little training.

Settings that match the reported run
------------------------------------
* Confidence gate of 3 visits (``GATE`` below). The main run uses the
  pipeline default of 5; the scale-sensitivity run used 3, so the gate is
  passed explicitly here rather than taken from ``sen_pipeline``.
* Seed 42 (``sen_pipeline.GLOBAL_SEED``).

Outputs
-------
Checkpoints are saved under names ending in ``_1050ep`` so that this run can
never overwrite the 150-episode checkpoints used by Notebooks 03 and 04:

    rl_run_results_1050ep, rl_run_q_table_1050ep, baseline_run_results_1050ep

Notebook 05 reads these names.

Data availability
-----------------
The checkpoints from the reported run were not retained. Notebook 05 keeps
the outputs recorded when that run was analysed. Re-running this script
needs an OpenRouter key and will not reproduce those numbers exactly,
because the API takes no seed and replies are sampled at temperature 0.7.

Usage
-----
    export OPENROUTER_API_KEY=...      # or put it in .env
    python run_e2_scaled.py            # N_PER_TYPE=350 by default

The run takes about 1-2 hours and costs under GBP 2 with the default model.
It is not resumable: if it is interrupted, start it again.
"""

import os
import sys

import sen_pipeline as sp

EPISODES_PER_TYPE = int(os.environ.get("N_PER_TYPE", "350"))
GATE = 3                      # confidence gate used in the reported run
SEED = sp.GLOBAL_SEED
SUFFIX = "_1050ep" if EPISODES_PER_TYPE == 350 else f"_{EPISODES_PER_TYPE * 3}ep"


def coverage(q_table, gate=GATE):
    """Count how much of the state-action space the trained router can use.

    Parameters
    ----------
    q_table : sen_pipeline.QLearningTable
        The Q-table after training.
    gate : int
        Minimum visit count for a cell to count as "past the gate".

    Returns
    -------
    tuple[int, int, int]
        (cells past the gate, total cells, states visited at least once).
    """
    states = list(sp.enumerate_all_states())
    actions = list(sp.ACTION_SPACE)
    confident = sum(1 for s in states for a in actions
                    if q_table.get_visit_count(s, a) >= gate)
    visited = sum(1 for s in states
                  if any(q_table.get_visit_count(s, a) > 0 for a in actions))
    return confident, len(states) * len(actions), visited


def train(confidence_threshold):
    """Run one condition from a fresh Q-table.

    Parameters
    ----------
    confidence_threshold : int
        Visits a cell needs before the router trusts its learned value.
        A very large value disables the learned policy (heuristic baseline).

    Returns
    -------
    tuple[list, list, sen_pipeline.QLearningTable]
        Episode results, failed episodes, and the trained Q-table.
    """
    q = sp.QLearningTable()
    q.initialise_all_entries(sp.enumerate_all_states(), sp.ACTION_SPACE)
    results, failures = sp.run_simulation(
        episodes_per_learner_type=EPISODES_PER_TYPE,
        seed=SEED,
        q_table=q,
        confidence_threshold=confidence_threshold,
        checkpoint_filename=f"phase10_scaled{SUFFIX}_checkpoint.csv",
    )
    return results, failures, q


def main():
    """Train both conditions, save checkpoints, and print the coverage check."""
    sp.bootstrap()

    n = EPISODES_PER_TYPE * 3
    print(f"=== Scale-sensitivity run: {n} episodes/condition, gate {GATE}, seed {SEED} ===")

    print("[1/2] RL router ...")
    rl_results, rl_fail, q_rl = train(GATE)
    sp.save_checkpoint(f"rl_run_results{SUFFIX}", rl_results,
                       label=f"{len(rl_results)}-episode scale-sensitivity RL run (gate {GATE}, seed {SEED})")
    sp.save_checkpoint(f"rl_run_q_table{SUFFIX}", q_rl,
                       label="Final Q-table, scale-sensitivity RL run")

    print("[2/2] Heuristic baseline ...")
    bl_results, bl_fail, _ = train(10 ** 9)   # learned policy never trusted
    sp.save_checkpoint(f"baseline_run_results{SUFFIX}", bl_results,
                       label=f"{len(bl_results)}-episode scale-sensitivity baseline (seed {SEED})")

    confident, total, visited = coverage(q_rl)
    print("\n=== DONE ===")
    print(f"RL episodes       : {len(rl_results)} completed, {len(rl_fail)} failed")
    print(f"Baseline episodes : {len(bl_results)} completed, {len(bl_fail)} failed")
    print(f"Cells past gate   : {confident} / {total} = {100 * confident / total:.1f}%")
    print(f"States visited    : {visited} / 27")
    print(f"Saved             : rl_run_results{SUFFIX}, rl_run_q_table{SUFFIX}, baseline_run_results{SUFFIX}")


if __name__ == "__main__":
    main()
