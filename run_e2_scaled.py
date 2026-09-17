#!/usr/bin/env python3
"""
Scaled, disconnect-safe RL-vs-heuristic training (Experiment E2).

WHY THIS EXISTS
---------------
The notebook default trains the Q-learning router for only 150 episodes, but the
state-action space has 189 cells and the router only trusts a cell after it has
been visited a few times. At 150 episodes the gate is almost never reached
(~5% of cells), so the learned router is barely engaged and E2/E5 largely compare
the heuristic with itself — the "under-training" limitation.

This script trains for many more episodes so the gate is actually reached across
most of the space, giving a FAIR test of RL routing. It is RESUMABLE: if the run
is interrupted (dropped connection, killed job), just run it again and it
continues from the last checkpoint — it never repeats completed episodes.

HOW TO RUN IT (on Viper, so a browser disconnect cannot kill it)
----------------------------------------------------------------
    export OPENROUTER_API_KEY='sk-or-...'
    nohup python run_e2_scaled.py > train.log 2>&1 &

Watch progress any time (safe to close the browser afterwards):
    tail -f train.log

If it stops for any reason, just run the same nohup line again — it resumes.
When it prints "=== DONE ===", open Notebooks 3 and 4 and re-run them; they will
load the checkpoints this script produced and regenerate all analysis/figures.

THE ONE NUMBER TO CHECK
-----------------------
At the end it prints "Cells past gate : X / 189 = Y%". Success = Y rises well
above the old ~5% (target ~60%+). If it does, the under-training is fixed.
"""

import os
import sys

import sen_pipeline as sp

# ======================================================================
# Scale parameter for the extended routing run.
# 350 per learner type = 1,050 episodes per condition (7x the 150-episode run).
# Raise it if coverage (printed at the end) is still below target.
# ======================================================================
EPISODES_PER_TYPE = int(os.environ.get("N_PER_TYPE", "350"))
SEED = sp.GLOBAL_SEED


def coverage(q_table):
    """Return (confident_cells, total_cells, states_visited)."""
    states = list(sp.enumerate_all_states())
    actions = list(sp.ACTION_SPACE)
    total = len(states) * len(actions)
    confident = sum(
        1 for s in states for a in actions
        if q_table.get_visit_count(s, a) >= sp.MIN_VISITS_FOR_CONFIDENCE
    )
    states_visited = sum(
        1 for s in states if any(q_table.get_visit_count(s, a) > 0 for a in actions)
    )
    return confident, total, states_visited


def main():
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("ERROR: set your key first —  export OPENROUTER_API_KEY='sk-or-...'")

    sp.bootstrap()  # builds the OpenRouter client + runtime state
    total = EPISODES_PER_TYPE * 3
    print(f"=== Scaled E2 training ===")
    print(f"episodes/condition : {total} ({EPISODES_PER_TYPE} per learner type)")
    print(f"confidence gate    : {sp.MIN_VISITS_FOR_CONFIDENCE} visits")
    print(f"seed               : {SEED}")
    print("Resumable: re-run this script if interrupted; it continues.\n")

    # --- 1/2: RL router (learned policy), resumable -------------------
    print("[1/2] Training the RL router ...")
    q_rl = sp.QLearningTable()
    q_rl.initialise_all_entries(sp.enumerate_all_states(), sp.ACTION_SPACE)
    rl_results, rl_failures = sp.run_simulation(
        episodes_per_learner_type=EPISODES_PER_TYPE,
        seed=SEED,
        q_table=q_rl,
        resume_checkpoint="rl_run_progress",
    )
    # The authoritative Q-table (correct even after a resume) lives in the
    # progress checkpoint; use it for the final saved artifacts.
    q_rl_final = sp.load_checkpoint("rl_run_progress")["q_table"]
    sp.save_checkpoint("rl_run_results", rl_results,
                       label=f"{len(rl_results)}-episode scaled RL run (seed {SEED})")
    sp.save_checkpoint("rl_run_q_table", q_rl_final,
                       label="Final Q-table, scaled RL run")
    sp.set_runtime(Q_TABLE=q_rl_final)

    # --- 2/2: Heuristic baseline (RL disabled via huge gate), resumable
    print("\n[2/2] Training the heuristic baseline ...")
    q_bl = sp.QLearningTable()
    q_bl.initialise_all_entries(sp.enumerate_all_states(), sp.ACTION_SPACE)
    bl_results, bl_failures = sp.run_simulation(
        episodes_per_learner_type=EPISODES_PER_TYPE,
        seed=SEED,
        q_table=q_bl,
        confidence_threshold=10 ** 9,  # forces heuristic on every decision
        resume_checkpoint="baseline_run_progress",
    )
    sp.save_checkpoint("baseline_run_results", bl_results,
                       label=f"{len(bl_results)}-episode scaled baseline (seed {SEED})")

    # --- Coverage report: the success metric -------------------------
    confident, cells_total, states_visited = coverage(q_rl_final)
    print("\n=== DONE ===")
    print(f"RL episodes        : {len(rl_results)} completed, {len(rl_failures)} failed")
    print(f"Baseline episodes  : {len(bl_results)} completed, {len(bl_failures)} failed")
    print(f"Cells past gate    : {confident} / {cells_total} = "
          f"{100 * confident / cells_total:.1f}%   (was ~5% at 150 episodes)")
    print(f"States visited     : {states_visited} / 27")
    print("Saved checkpoints  : rl_run_results, rl_run_q_table, baseline_run_results")
    print("\nNext: open Notebooks 3 and 4 and re-run them to regenerate the analysis.")
    print("If 'Cells past gate' is still low, raise EPISODES_PER_TYPE and re-run.")


if __name__ == "__main__":
    main()
