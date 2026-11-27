#!/usr/bin/env python3
"""run_calibrated_corrected.py - corrected (exploring) E2/E4 under the calibrated learner, offline.

Why this script exists
----------------------
Inspection of the reported population checkpoints showed the as-registered router cannot
test either question: training has no exploration, so it only ever tries the heuristic's
own choice (<=2 distinct agents in any state); the learned policy acts in 5/27 states; and
the six-component and scalar E4 policies make identical decisions in 27/27 states. The
learned policy's exclusion of query intent and its heavy reliance on the heuristic default
stem from the same design. This script is a clearly-labelled CORRECTED variant that removes those
three structural blocks while keeping everything else identical:

1. Exploration: epsilon-greedy behaviour policy during training (default eps = 0.2); with
   probability eps the router tries a uniformly random agent. Evaluation is greedy and frozen.
2. Budget: more training rounds per learner (default 20 -> 1,800 steps per policy, vs 180).
3. Intent-aware state (``--intent-state``): the query type joins the RL state, so the learned
   policy has the same information as the heuristic.

Unchanged: learner (calibrated, own sampled start), population, cached replies, query labels,
reward function, Q-update rule (running mean of reward per state-action, as in
``sen_pipeline.update_q_value``), the 5-visit confidence gate with heuristic fallback,
held-out queries and seeds, and the paired statistics (``run_r4_online.paired_report``).
Zero API calls (every agent's reply exists for every learner x query in the filled cache).

Precondition checks reported before any result is interpreted (so a null cannot be a
non-test again): state-action coverage, share of decisions taken by the learned policy,
and the number of states where the E4 policies choose differently.

Usage
-----
    python run_calibrated_corrected.py --intent-state --seeds 42 43 44 45 46
    python run_calibrated_corrected.py --epsilon 0.1 --rounds 10
    python run_calibrated_corrected.py --learner r3combined --intent-state   # original learner (control)

Learner switch (control analysis)
---------------------------------
``--learner r3combined`` swaps in the learner the reported population runs used
(``r4_population.build_population_learner``: R3 `combined` dynamics, 22-query tiered bank,
difficulty-dependent update), so the router fix can be separated from the learner change.
With ``--epsilon 0 --rounds 2`` and no ``--intent-state`` this script reproduces the
as-registered design exactly (gated greedy training, heuristic fallback, same update and
tie-breaking), which is used as an equivalence check against ``run_calibrated_offline.py``.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict

import numpy as np
import pandas as pd

import run_calibrated_offline as base  # noqa: E402  (pins cwd, loads modules)
from run_calibrated_offline import (  # noqa: E402
    ACTION_SPACE, GLOBAL_SEED, MIN_VISITS_FOR_CONFIDENCE, REWARD_CONFIG, AgentResponse, CALIBRATED,
    OfflineCacheMiss, TutoringState, calculate_theory_grounded_reward,
    heuristic_route, r4, sample_population, sp,
)
from r4_population import build_population_learner  # noqa: E402

LEARNER = "calibrated"   # set from --learner in main()
#: Dedicated RNG for exploration (re-seeded per training run). Keeping it separate from the
#: global ``random`` stream means learner noise and query draws are identical across epsilon
#: settings, so exploration is the only thing that changes between arms.
EXPLORE_RNG = random.Random(0)


def make_learner(pl):
    """Build the learner for one population member under the selected dynamics.

    Parameters
    ----------
    pl : PopulationLearner
        Population member.

    Returns
    -------
    SimulatedLearner
        ``CalibratedSimulatedLearner`` (default) or the reported R3-`combined` learner.
    """
    return base.build_learner(pl) if LEARNER == "calibrated" else build_population_learner(pl)


def draw_query(lr):
    """Draw one query from the learner's own generator.

    Parameters
    ----------
    lr : SimulatedLearner
        Learner (R3 learners stash the drawn query's difficulty on ``_current_difficulty``).

    Returns
    -------
    tuple[str, float or None]
        (query text, difficulty; None for the calibrated learner, which ignores it).
    """
    _, qtext = lr.generate_query()
    return qtext, getattr(lr, "_current_difficulty", None)


def build_queries(population, k, seed):
    """Fixed per-learner held-out (query, difficulty) pairs, identical across conditions.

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
    dict[int, list[tuple[str, float or None]]]
        learner_id -> held-out queries with difficulty.
    """
    out = {}
    for pl in population:
        sp.set_all_seeds(seed + pl.learner_id)
        probe = make_learner(pl)
        out[pl.learner_id] = [draw_query(probe) for _ in range(k)]
    return out


class TabularQ:
    """Running-mean Q-table with visit counts over a hashable state key.

    Uses exactly the update of ``sen_pipeline.update_q_value``:
    ``q_new = (q_old * (n - 1) + reward) / n`` (unvisited entries are 0 with 0 visits).
    """

    def __init__(self) -> None:
        """Create an empty table (all Q-values 0, all visit counts 0)."""
        self.q = defaultdict(float)
        self.n = defaultdict(int)

    def update(self, key, action, reward: float) -> None:
        """Apply one running-mean update for (key, action).

        Parameters
        ----------
        key : tuple
            State key.
        action : TutoringStrategy
            Chosen agent.
        reward : float
            Observed reward in [0, 1].
        """
        self.n[(key, action)] += 1
        n = self.n[(key, action)]
        self.q[(key, action)] = round((self.q[(key, action)] * (n - 1) + reward) / n, 4)

    def greedy(self, key):
        """Return (best action, its visit count) for a state key (ties -> ACTION_SPACE order).

        Parameters
        ----------
        key : tuple
            State key.

        Returns
        -------
        tuple[TutoringStrategy, int]
            Highest-Q action and how often it was tried.
        """
        best = max(ACTION_SPACE, key=lambda a: self.q[(key, a)])
        return best, self.n[(key, best)]


def state_key(state, classification, intent: bool) -> tuple:
    """Build the RL state key; optionally include query intent.

    Parameters
    ----------
    state : TutoringState
        Knowledge level, emotional state, learner type.
    classification : QueryClassification
        Query labels (type used when ``intent`` is True).
    intent : bool
        Include the query type in the state.

    Returns
    -------
    tuple
        Hashable state key.
    """
    k = (state.knowledge_level.value, state.emotional_state.value, state.learner_type.value)
    return k + (classification.query_type.value,) if intent else k


def step(lr, lid, qtext, difficulty, *, table, intent, epsilon, train, reward_override, draw):
    """One offline interaction with gated greedy routing (+ epsilon exploration in training).

    Parameters
    ----------
    lr : CalibratedSimulatedLearner
        Learner (updated in place).
    lid : int
        Population id.
    qtext : str
        Query text.
    difficulty : float or None
        Query difficulty (used only by the R3 learner).
    table : TabularQ or None
        Policy table; None = pure heuristic.
    intent : bool
        Intent-aware state key.
    epsilon : float
        Exploration probability (training only).
    train : bool
        Update the table (training) or not (frozen evaluation).
    reward_override : callable or None
        Scalar-reward arm for E4.
    draw : int
        Label draw.

    Returns
    -------
    dict
        Reward, components, decision basis, SEN-match, pre/post confidence.
    """
    classification = base.LABELS["classify"][qtext][draw]
    sentiment = base.LABELS["sentiment"][qtext][draw]
    state = TutoringState(knowledge_level=lr.current_state.knowledge_level,
                          emotional_state=sentiment.emotional_state,
                          learner_type=lr.learner_profile.learner_type)
    key = state_key(state, classification, intent) if table is not None else None
    if table is None:
        strat, basis = heuristic_route(state, classification), "heuristic"
    elif train and epsilon > 0 and EXPLORE_RNG.random() < epsilon:
        strat, basis = EXPLORE_RNG.choice(ACTION_SPACE), "explore"
    else:
        best, visits = table.greedy(key)
        strat, basis = ((best, "rl_policy") if visits >= MIN_VISITS_FOR_CONFIDENCE
                        else (heuristic_route(state, classification), "heuristic"))
    ck = (lid, qtext, strat.value)
    if ck not in base.RESP:
        raise OfflineCacheMiss(f"no cached reply for {ck}")
    resp = AgentResponse(text=base.RESP[ck], agent_name=f"cached:{strat.value}",
                         strategy_used=strat, latency_seconds=0.0)
    pre, post = lr.process_response(resp, difficulty=difficulty)
    reward, comp = calculate_theory_grounded_reward(
        response=resp, learner_profile=lr.learner_profile, knowledge_level=state.knowledge_level,
        pre_state=pre, post_state=post, config=REWARD_CONFIG)
    if reward_override is not None:
        reward = reward_override(reward, comp, pre, post)
    if train:
        table.update(key, strat, reward)
    row = {"reward": reward, "decision_basis": basis, "strategy": strat.value,
           "sen_match": int(strat.value == f"{lr.learner_profile.learner_type.value}_specialized"),
           "pre_conf": pre.confidence, "post_conf": post.confidence, "state_key": key}
    row.update(comp.as_dict())
    return row


def train(population, *, seed, rounds, epsilon, intent, reward_override, draw):
    """Train one policy by population round-robin with epsilon-greedy exploration.

    Parameters
    ----------
    population : list[PopulationLearner]
        The 90 learners.
    seed : int
        Training seed.
    rounds : int
        Training episodes per learner.
    epsilon : float
        Exploration probability.
    intent : bool
        Intent-aware state.
    reward_override : callable or None
        None = six-component reward; scalar arm otherwise.
    draw : int
        Label draw.

    Returns
    -------
    tuple[TabularQ, set]
        The frozen table and the set of state keys seen in training.
    """
    sp.set_all_seeds(seed)
    EXPLORE_RNG.seed(seed + 99991)
    table, seen = TabularQ(), set()
    learners = {pl.learner_id: make_learner(pl) for pl in population}
    for _ in range(rounds):
        for pl in population:
            lr = learners[pl.learner_id]
            qtext, d = draw_query(lr)
            seen.add(step(lr, pl.learner_id, qtext, d, table=table, intent=intent, epsilon=epsilon,
                          train=True, reward_override=reward_override, draw=draw)["state_key"])
    return table, seen


def evaluate(population, queries, *, table, intent, seed, draw, label):
    """Frozen greedy evaluation on each learner's held-out queries (as the as-registered run).

    Parameters
    ----------
    population : list[PopulationLearner]
        The 90 learners.
    queries : dict[int, list[tuple[str, float or None]]]
        Held-out (query, difficulty) pairs per learner.
    table : TabularQ or None
        Frozen policy, or None for the heuristic.
    intent : bool
        Intent-aware state.
    seed : int
        Evaluation base seed.
    draw : int
        Label draw.
    label : str
        Condition name.

    Returns
    -------
    pandas.DataFrame
        Per-learner means (reward, sen_compliance, learning_gain, sen_match, rl_share).
    """
    rows = []
    for pl in population:
        lr = make_learner(pl)
        recs = []
        for e, (qtext, d) in enumerate(queries[pl.learner_id]):
            sp.set_all_seeds(seed + pl.learner_id * 100 + e)
            recs.append(step(lr, pl.learner_id, qtext, d, table=table, intent=intent, epsilon=0.0,
                             train=False, reward_override=None, draw=draw))
        d = pd.DataFrame(recs)
        rows.append({"condition": label, "learner_id": pl.learner_id, "learner_type": pl.learner_type.value,
                     "reward": d["reward"].mean(), "sen_compliance": d["sen_compliance"].mean(),
                     "learning_gain": d["learning_gain"].mean(), "sen_match": d["sen_match"].mean(),
                     "rl_share": (d["decision_basis"] == "rl_policy").mean()})
    return pd.DataFrame(rows)


def coverage(table, seen):
    """Summarise how much of the problem the trained policy actually explored.

    Parameters
    ----------
    table : TabularQ
        Trained table.
    seen : set
        State keys visited in training.

    Returns
    -------
    dict
        States seen, share of their state-action pairs tried, share of states where the
        policy (not the heuristic) would act, and mean distinct agents tried per state.
    """
    tried = [sum(table.n[(k, a)] > 0 for a in ACTION_SPACE) for k in seen]
    gated = [table.greedy(k)[1] >= MIN_VISITS_FOR_CONFIDENCE for k in seen]
    return {"states_seen": len(seen), "pairs_tried_share": round(sum(tried) / (7 * len(seen)), 3),
            "agents_tried_per_state": round(float(np.mean(tried)), 2),
            "policy_acts_share_of_states": round(float(np.mean(gated)), 3)}


def main() -> None:
    """Run the corrected E2/E4 for each seed; print precondition checks and paired results."""
    ap = argparse.ArgumentParser(description="Corrected (exploring) E2/E4 under the calibrated learner.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[GLOBAL_SEED])
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--intent-state", action="store_true")
    ap.add_argument("--label-draw", type=int, default=0)
    ap.add_argument("--eval-k", type=int, default=5)
    ap.add_argument("--learner", choices=["calibrated", "r3combined"], default="calibrated")
    ap.add_argument("--reply-set", type=int, default=1,
                    help="cached reply draw to replay (set 2 covers the 10-query base bank, i.e. the calibrated learner)")
    args = ap.parse_args()
    base.REPLY_SET = args.reply_set
    global LEARNER
    LEARNER = args.learner

    sp.bootstrap(with_llm_client=False, verbose=False)
    base.load_caches()
    population = sample_population(30, seed=GLOBAL_SEED)
    tag = (f"corrected_{args.learner}_s{'-'.join(map(str, args.seeds))}_e{args.epsilon}_r{args.rounds}"
           f"{'_intent' if args.intent_state else ''}_d{args.label_draw}"
           f"{'' if args.reply_set == 1 else f'_rep{args.reply_set}'}")
    R, D, P = [], [], []
    for s in args.seeds:
        queries = build_queries(population, args.eval_k, s + 2024)
        kw = dict(seed=s, rounds=args.rounds, epsilon=args.epsilon, intent=args.intent_state, draw=args.label_draw)
        t_rl, seen_rl = train(population, reward_override=None, **kw)
        t_sc, seen_sc = train(population, reward_override=r4.scalar_reward_lg, **kw)
        heur = evaluate(population, queries, table=None, intent=args.intent_state, seed=s + 7,
                        draw=args.label_draw, label="heuristic")
        rl = evaluate(population, queries, table=t_rl, intent=args.intent_state, seed=s + 7,
                      draw=args.label_draw, label="rl_multidim")
        sc = evaluate(population, queries, table=t_sc, intent=args.intent_state, seed=s + 7,
                      draw=args.label_draw, label="rl_scalar")
        shared = seen_rl & seen_sc
        differ = sum(t_rl.greedy(k)[0] != t_sc.greedy(k)[0] for k in shared)
        diag = {**{f"multidim_{k}": v for k, v in coverage(t_rl, seen_rl).items()},
                **{f"scalar_{k}": v for k, v in coverage(t_sc, seen_sc).items()},
                "E4_policies_differ_states": f"{differ}/{len(shared)}",
                "eval_rl_share_multidim": round(rl["rl_share"].mean(), 3),
                "eval_rl_share_scalar": round(sc["rl_share"].mean(), 3), "seed": s}
        res = pd.concat([
            pd.DataFrame(r4.paired_report(rl, heur, "reward", "rl", "heuristic")).assign(experiment="E2_reward"),
            pd.DataFrame(r4.paired_report(rl, sc, "learning_gain", "multidim", "scalar")).assign(experiment="E4_learning_gain"),
        ], ignore_index=True).assign(seed=s)
        R.append(res); D.append(diag); P.append(pd.concat([heur, rl, sc]).assign(seed=s))
        print(f"\n=== {args.learner} | seed {s} | eps {args.epsilon} | rounds {args.rounds} | intent {args.intent_state} ===")
        for k, v in diag.items():
            print(f"  {k}: {v}")
        print(res.drop(columns=["seed"]).to_string(index=False))
    out = base.OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(R).to_csv(out / f"results_{tag}.csv", index=False)
    pd.DataFrame(D).to_csv(out / f"diagnostics_{tag}.csv", index=False)
    pd.concat(P).to_csv(out / f"per_learner_{tag}.csv", index=False)
    print(f"\nSaved to outputs/calibrated/ (tag {tag}). API calls made: 0.")


if __name__ == "__main__":
    main()
