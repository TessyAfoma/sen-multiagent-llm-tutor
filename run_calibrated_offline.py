#!/usr/bin/env python3
"""run_calibrated_offline.py - Step 3: E2 and E4 under the calibrated learner, fully offline.

Why this script exists
----------------------
The registered routing (E2) and reward (E4) results were obtained with a hand-specified,
saturating learner. This script re-runs both experiments on the same
90-learner population with the ASSISTments-calibrated learner (``calibrated_learner.py``)
and asks whether the nulls survive an empirically-grounded learner.

What is identical to ``run_r4_online.py`` (the reported population E2/E4)
-------------------------------------------------------------------------
* Population: ``sample_population(30, seed=GLOBAL_SEED)`` - the same 90 learners.
* Design: E2 = RL router (confidence-gated Q-learning, MIN_VISITS gate) vs learner-aware
  heuristic; E4 = six-component vs scalar (learning-gain-only) reward. Policies trained by
  population round-robin (2 episodes/learner), frozen, then evaluated on 5 fixed held-out
  queries per learner; paired Wilcoxon across learners per SEN type and pooled, matched-pairs
  rank-biserial r and bootstrap 95% CI (``run_r4_online.paired_report``, unchanged).
* Seeding offsets: training seed s, held-out queries s+2024, evaluation s+7 (per learner/episode).
* Reward function, routing gate, heuristic and agent action space: unchanged.

What differs (and why)
----------------------
* Learner: ``CalibratedSimulatedLearner`` (BKT-calibrated update), carrying each population
  member's own sampled profile AND sampled starting confidence (the stock
  ``make_calibrated_factory`` would reset everyone to 0.30, erasing that heterogeneity).
  It draws queries from the 10-query base bank (the calibrated dynamics replace the R3
  harder-query remedy), and ignores difficulty by design.
* Tutor replies: read from the completed response cache (13,860 cells, one validated reply
  per learner x query x strategy) instead of fresh LLM calls. Every condition therefore sees
  the same reply for the same decision, so differences come from routing/reward only.
* Query intent/sentiment: read from ``query_label_cache`` (draw 0 = the single draw the live
  harness would make; ``--label-draw 1..4`` re-runs under alternative draws).
Zero API calls: the script refuses to run if any needed cache entry is missing.

Outputs (``outputs/calibrated/``)
---------------------------------
* ``results_<tag>.csv`` - paired test rows (E2 reward, E4 learning gain; per type + pooled).
* ``diagnostics_<tag>.csv`` - per condition: share of decisions taken by the learned policy,
  ceiling-pinning share, zero-gain share, mean final confidence.
* ``per_learner_<tag>.csv`` - per-learner means for every condition (for figures/audits).

Usage
-----
    python run_calibrated_offline.py                       # canonical: seed 42, label draw 0
    python run_calibrated_offline.py --seeds 42 43 44 45 46   # offline seed sweep
    python run_calibrated_offline.py --label-draw 2        # alternative label draw
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE)                      # sen_pipeline resolves output paths from the cwd
sys.path.insert(0, str(HERE))

import run_r4_online as r4  # noqa: E402  (reuses _route, scalar_reward_lg, paired_report)
import sen_pipeline as sp  # noqa: E402
from sen_pipeline import (  # noqa: E402
    ACTION_SPACE, GLOBAL_SEED, MIN_VISITS_FOR_CONFIDENCE, REWARD_CONFIG, AgentResponse,
    QLearningTable, TutoringState, calculate_theory_grounded_reward, enumerate_all_states,
    heuristic_route, update_q_value,
)
from calibrated_learner import CALIBRATED, CalibratedSimulatedLearner  # noqa: E402
from r4_population import sample_population  # noqa: E402

OUT_DIR = HERE / "outputs" / "calibrated"
RESP: dict = {}
LABELS: dict = {}
REPLY_SET = 1   # 1 = original cache; k>1 = independent extra draw (r1r2_response_cache_rep<k>.pkl)


class OfflineCacheMiss(RuntimeError):
    """Raised when a needed reply or label is absent (the run must stay at zero API calls)."""


def load_caches() -> None:
    """Load the response cache and the query-label cache into module globals.

    Raises
    ------
    FileNotFoundError
        If either checkpoint is missing (run ``fill_response_cache.py`` /
        ``build_label_cache.py`` on the Mac first).
    """
    ck = sp.CHECKPOINT_DIR
    name = "r1r2_response_cache" if REPLY_SET == 1 else f"r1r2_response_cache_rep{REPLY_SET}"
    with open(ck / f"{name}.pkl", "rb") as f:
        RESP.update(pickle.load(f)["cache"])
    with open(ck / "query_label_cache.pkl", "rb") as f:
        LABELS.update(pickle.load(f))


def build_learner(pl) -> CalibratedSimulatedLearner:
    """Build a calibrated learner for one population member, keeping its sampled start.

    Parameters
    ----------
    pl : PopulationLearner
        Population member (sampled profile and initial confidence).

    Returns
    -------
    CalibratedSimulatedLearner
        Learner with calibrated dynamics, the member's own profile gates and starting
        confidence.
    """
    return CalibratedSimulatedLearner(pl.profile, initial_confidence=pl.initial_confidence,
                                      config=CALIBRATED)


def step(lr, learner_id, qtext, *, q_table, heuristic_fn, reward_override, update_q, draw):
    """Run one offline interaction (mirrors ``run_r4_online._step`` without LLM calls).

    Parameters
    ----------
    lr : CalibratedSimulatedLearner
        The learner (state is updated in place).
    learner_id : int
        Population id (cache key).
    qtext : str
        Query text.
    q_table : QLearningTable or None
        Policy for gated RL routing; None = pure heuristic.
    heuristic_fn : callable
        Heuristic router (fallback when the RL gate is not met).
    reward_override : callable or None
        Replaces the six-component reward (E4 scalar arm) for the Q-update.
    update_q : bool
        True during training, False during frozen evaluation.
    draw : int
        Which stored label draw to use for intent/sentiment.

    Returns
    -------
    dict
        Reward, its six components, decision basis, SEN-match flag, pre/post confidence.

    Raises
    ------
    OfflineCacheMiss
        If the reply for the chosen (learner, query, strategy) is not cached.
    """
    classification = LABELS["classify"][qtext][draw]
    sentiment = LABELS["sentiment"][qtext][draw]
    state = TutoringState(knowledge_level=lr.current_state.knowledge_level,
                          emotional_state=sentiment.emotional_state,
                          learner_type=lr.learner_profile.learner_type)
    if q_table is not None:
        strat, basis = r4._route(state, classification, q_table, ACTION_SPACE, heuristic_fn,
                                 MIN_VISITS_FOR_CONFIDENCE)
    else:
        strat, basis = heuristic_fn(state, classification), "heuristic"
    key = (learner_id, qtext, strat.value)
    if key not in RESP:
        raise OfflineCacheMiss(f"no cached reply for {key}")
    resp = AgentResponse(text=RESP[key], agent_name=f"cached:{strat.value}",
                         strategy_used=strat, latency_seconds=0.0)
    pre, post = lr.process_response(resp, difficulty=None)
    reward, comp = calculate_theory_grounded_reward(
        response=resp, learner_profile=lr.learner_profile, knowledge_level=state.knowledge_level,
        pre_state=pre, post_state=post, config=REWARD_CONFIG)
    if reward_override is not None:
        reward = reward_override(reward, comp, pre, post)
    if update_q:
        update_q_value(state=state, action=strat, reward=reward, q_table=q_table)
    row = {"reward": reward, "decision_basis": basis, "strategy": strat.value,
           "sen_match": int(strat.value == f"{lr.learner_profile.learner_type.value}_specialized"),
           "pre_conf": pre.confidence, "post_conf": post.confidence}
    row.update(comp.as_dict())
    return row


def train_policy(population, *, seed, episodes_per_learner, reward_override, draw):
    """Train one Q-table by population round-robin (mirrors ``run_r4_online.train_policy``).

    Parameters
    ----------
    population : list[PopulationLearner]
        The 90 learners.
    seed : int
        Training seed.
    episodes_per_learner : int
        Rounds over the population.
    reward_override : callable or None
        None = six-component reward; ``r4.scalar_reward_lg`` = learning-gain-only.
    draw : int
        Label draw.

    Returns
    -------
    QLearningTable
        The trained, then frozen, policy.
    """
    sp.set_all_seeds(seed)
    q_table = QLearningTable()
    q_table.initialise_all_entries(enumerate_all_states(), ACTION_SPACE)
    learners = {pl.learner_id: build_learner(pl) for pl in population}
    for _ in range(episodes_per_learner):
        for pl in population:
            lr = learners[pl.learner_id]
            _, qtext = lr.generate_query()
            step(lr, pl.learner_id, qtext, q_table=q_table, heuristic_fn=heuristic_route,
                 reward_override=reward_override, update_q=True, draw=draw)
    return q_table


def build_queries(population, k, seed):
    """Fixed per-learner held-out queries, drawn by each learner's own generator.

    Parameters
    ----------
    population : list[PopulationLearner]
        The 90 learners.
    k : int
        Held-out queries per learner.
    seed : int
        Query seed (per learner: seed + learner_id).

    Returns
    -------
    dict[int, list[str]]
        learner_id -> list of query texts, identical across conditions (paired design).
    """
    out = {}
    for pl in population:
        sp.set_all_seeds(seed + pl.learner_id)
        probe = build_learner(pl)
        out[pl.learner_id] = [probe.generate_query()[1] for _ in range(k)]
    return out


def eval_condition(population, queries, *, q_table, base_seed, draw, label):
    """Evaluate one condition per learner on its held-out queries (frozen policy).

    Parameters
    ----------
    population : list[PopulationLearner]
        The 90 learners.
    queries : dict[int, list[str]]
        Held-out queries per learner.
    q_table : QLearningTable or None
        Frozen policy, or None for the pure heuristic.
    base_seed : int
        Evaluation seed (per episode: base_seed + learner_id*100 + e).
    draw : int
        Label draw.
    label : str
        Condition name recorded in the output.

    Returns
    -------
    pandas.DataFrame
        One row per learner: means of reward, sen_compliance, learning_gain, sen_match,
        plus rl_share (policy-taken decisions), zero-gain share, ceiling share, final confidence.
    """
    rows = []
    for pl in population:
        lr = build_learner(pl)
        recs = []
        for e, qtext in enumerate(queries[pl.learner_id]):
            sp.set_all_seeds(base_seed + pl.learner_id * 100 + e)
            recs.append(step(lr, pl.learner_id, qtext, q_table=q_table, heuristic_fn=heuristic_route,
                             reward_override=None, update_q=False, draw=draw))
        d = pd.DataFrame(recs)
        rows.append({"condition": label, "learner_id": pl.learner_id,
                     "learner_type": pl.learner_type.value,
                     "reward": d["reward"].mean(), "sen_compliance": d["sen_compliance"].mean(),
                     "learning_gain": d["learning_gain"].mean(), "sen_match": d["sen_match"].mean(),
                     "rl_share": (d["decision_basis"] == "rl_policy").mean(),
                     "zero_gain_share": (d["post_conf"] - d["pre_conf"] <= 0).mean(),
                     "ceiling_share": (d["post_conf"] >= CALIBRATED.plateau - 1e-3).mean(),
                     "final_conf": d["post_conf"].iloc[-1]})
    return pd.DataFrame(rows)


def run_one(population, *, seed, draw, train_per_learner, eval_k, experiments):
    """Run E2 and/or E4 for one (seed, label draw) and return results, diagnostics, per-learner.

    Parameters
    ----------
    population : list[PopulationLearner]
        The 90 learners.
    seed : int
        Base seed (training s, queries s+2024, evaluation s+7).
    draw : int
        Label draw.
    train_per_learner : int
        Training episodes per learner per policy.
    eval_k : int
        Held-out queries per learner.
    experiments : list[str]
        Subset of {"E2", "E4"}.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]
        (paired-test rows, condition diagnostics, per-learner table).
    """
    queries = build_queries(population, eval_k, seed + 2024)
    tables, per = [], []
    if "E2" in experiments:
        q_rl = train_policy(population, seed=seed, episodes_per_learner=train_per_learner,
                            reward_override=None, draw=draw)
        rl = eval_condition(population, queries, q_table=q_rl, base_seed=seed + 7, draw=draw, label="E2_rl")
        heur = eval_condition(population, queries, q_table=None, base_seed=seed + 7, draw=draw, label="E2_heuristic")
        tables.append(pd.DataFrame(r4.paired_report(rl, heur, "reward", "rl", "heuristic")).assign(experiment="E2_reward"))
        per += [rl, heur]
    if "E4" in experiments:
        q_multi = train_policy(population, seed=seed, episodes_per_learner=train_per_learner,
                               reward_override=None, draw=draw)
        q_scalar = train_policy(population, seed=seed, episodes_per_learner=train_per_learner,
                                reward_override=r4.scalar_reward_lg, draw=draw)
        multi = eval_condition(population, queries, q_table=q_multi, base_seed=seed + 7, draw=draw, label="E4_multidim")
        scalar = eval_condition(population, queries, q_table=q_scalar, base_seed=seed + 7, draw=draw, label="E4_scalar")
        tables.append(pd.DataFrame(r4.paired_report(multi, scalar, "learning_gain", "multidim", "scalar"))
                      .assign(experiment="E4_learning_gain"))
        per += [multi, scalar]
    per_df = pd.concat(per, ignore_index=True).assign(seed=seed, label_draw=draw)
    diag = (per_df.groupby("condition")[["rl_share", "zero_gain_share", "ceiling_share", "final_conf",
                                          "reward", "learning_gain", "sen_match"]].mean().round(4)
            .reset_index().assign(seed=seed, label_draw=draw))
    res = pd.concat(tables, ignore_index=True).assign(seed=seed, label_draw=draw)
    return res, diag, per_df


def main() -> None:
    """Parse arguments, run every requested (seed, draw), and save the result tables."""
    ap = argparse.ArgumentParser(description="E2/E4 under the calibrated learner, offline.")
    ap.add_argument("--experiments", nargs="+", default=["E2", "E4"], choices=["E2", "E4"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[GLOBAL_SEED])
    ap.add_argument("--label-draw", type=int, default=0)
    ap.add_argument("--train-per-learner", type=int, default=2)
    ap.add_argument("--eval-k", type=int, default=5)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--reply-set", type=int, default=1, help="which cached reply draw to replay")
    args = ap.parse_args()
    global REPLY_SET
    REPLY_SET = args.reply_set

    sp.bootstrap(with_llm_client=False, verbose=False)
    load_caches()
    population = sample_population(30, seed=GLOBAL_SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag or (f"s{'-'.join(map(str, args.seeds))}_d{args.label_draw}_t{args.train_per_learner}"
                       f"{'' if args.reply_set == 1 else f'_rep{args.reply_set}'}")

    R, D, P = [], [], []
    for s in args.seeds:
        res, diag, per = run_one(population, seed=s, draw=args.label_draw,
                                 train_per_learner=args.train_per_learner, eval_k=args.eval_k,
                                 experiments=args.experiments)
        R.append(res); D.append(diag); P.append(per)
        print(f"\n=== seed {s} | label draw {args.label_draw} ===")
        print(res.drop(columns=["seed", "label_draw"]).to_string(index=False))
        print(diag.drop(columns=["seed", "label_draw"]).to_string(index=False))
    pd.concat(R).to_csv(OUT_DIR / f"results_{tag}.csv", index=False)
    pd.concat(D).to_csv(OUT_DIR / f"diagnostics_{tag}.csv", index=False)
    pd.concat(P).to_csv(OUT_DIR / f"per_learner_{tag}.csv", index=False)
    print(f"\nSaved to {OUT_DIR.relative_to(HERE)}/ (tag {tag}). API calls made: 0.")


if __name__ == "__main__":
    main()
