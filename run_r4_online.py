#!/usr/bin/env python3
"""run_r4_online.py - R4 online runs: E1, E2, E4 across the learner population.

Re-runs the three experiments with the individual simulated learner as the
inferential unit (N per SEN type, default 30 -> 90 learners), instead of one
fixed profile per type. Each learner runs under the R3 `combined` dynamics
(via r4_population.build_population_learner), so the population is both
heterogeneous and non-saturating.

Experiments (all per-learner, paired within learner, tested across learners):
  * E1 - SEN-specialist vs generalist agents. Routing held at the heuristic for
    both arms so the ONLY difference is the agent set; outcome = mean SEN-compliance.
  * E2 - learned RL router vs learner-aware heuristic (full agent set for both);
    outcome = mean reward. The RL policy is trained once on the population, frozen,
    then both routers are evaluated on each learner's held-out queries.
  * E4 - six-component vs scalar (learning-gain-only) reward; outcome = mean
    learning gain. Two policies trained on the population, frozen, evaluated per learner.

Statistics: per SEN type and pooled, paired Wilcoxon signed-rank across learners,
matched-pairs rank-biserial effect size, bootstrap 95% CI.

Design choices protecting quota and the baseline:
  * The system under test is untouched; only the simulated-learner environment
    changes (R4) on top of the frozen R3 `combined` dynamics.
  * Trained policies and per-condition per-learner evaluations are checkpointed, so
    a re-run skips finished pieces with zero API calls (resume after a quota stop).
  * The submitted single-profile E1/E2/E4 remain the descriptive baseline (not recomputed here).

Usage:
    conda activate ai_env
    # OPENROUTER_API_KEY in .env or exported
    python run_r4_online.py                 # E1, E2, E4 at N=30/type
    python run_r4_online.py --experiments E1 E2
    python run_r4_online.py --n-per-type 20
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def load_dotenv(path: str = ".env") -> None:
    """Load KEY=VALUE lines from .env into os.environ (no overwrite of existing)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


load_dotenv()

import sen_pipeline as sp  # noqa: E402
from sen_pipeline import (  # noqa: E402
    LearnerType, TutoringState, TutoringStrategy, QueryType, EmotionalState,
    QLearningTable, RewardConfig, EthicalAgent,
    ACTION_SPACE, REWARD_CONFIG, GLOBAL_SEED, MIN_VISITS_FOR_CONFIDENCE, LLMQueryError,
    classify_query, infer_emotional_state, heuristic_route, get_agent_for_strategy,
    calculate_theory_grounded_reward, update_q_value, enumerate_all_states,
    save_checkpoint, load_checkpoint, checkpoint_is_complete,
)
from r4_population import sample_population, build_population_learner

# -- E1 generic (no-specialist) routing, copied from Notebook 4's harness -------
GENERIC_ACTION_SPACE = (
    TutoringStrategy.PEDAGOGICAL, TutoringStrategy.TECHNICAL,
    TutoringStrategy.ANALYSIS, TutoringStrategy.EMPATHIC,
)


def generic_heuristic_route(state, classification):
    """Generic counterpart to heuristic_route: CONCEPTUAL/PROCEDURAL map to
    generalist agents instead of the learner's SEN specialist."""
    if state.emotional_state == EmotionalState.NEGATIVE:
        return TutoringStrategy.EMPATHIC
    if classification.query_type == QueryType.FEEDBACK_REQUEST:
        return TutoringStrategy.ANALYSIS
    if classification.query_type == QueryType.EMOTIONAL_SUPPORT:
        return TutoringStrategy.EMPATHIC
    if classification.query_type == QueryType.PROCEDURAL:
        return TutoringStrategy.TECHNICAL
    return TutoringStrategy.PEDAGOGICAL


def _route(state, classification, q_table, action_space, heuristic_fn, confidence_threshold):
    """RL/heuristic gating over an injectable action space and heuristic."""
    q_values = {a: q_table.get_q_value(state, a) for a in action_space}
    best = max(q_values, key=q_values.get)
    if q_table.get_visit_count(state, best) >= confidence_threshold:
        return best, "rl_policy"
    return heuristic_fn(state, classification), "heuristic"


#: Query-text -> classification / sentiment caches. Both depend ONLY on the query
#: text, and the held-out query set is small and reused across all learners and
#: conditions, so computing each once (instead of per episode) removes ~2 of the 4
#: LLM calls per episode with no change in meaning (a query's class/sentiment is a
#: function of the query). Populated lazily via the wrappers below.
_CLASSIFY_CACHE: dict = {}
_SENTIMENT_CACHE: dict = {}


def _classify_cached(qtext):
    """classify_query(qtext) memoised on the query text."""
    if qtext not in _CLASSIFY_CACHE:
        _CLASSIFY_CACHE[qtext] = classify_query(qtext)
    return _CLASSIFY_CACHE[qtext]


def _sentiment_cached(qtext):
    """infer_emotional_state(qtext) memoised on the query text."""
    if qtext not in _SENTIMENT_CACHE:
        _SENTIMENT_CACHE[qtext] = infer_emotional_state(qtext)
    return _SENTIMENT_CACHE[qtext]


def _respond_nonempty(agent, query, learner_profile, tries=6):
    """agent.respond() retried until non-empty text; raises LLMQueryError if all empty."""
    for _ in range(tries):
        resp = agent.respond(query=query, learner_profile=learner_profile)
        if resp.text and resp.text.strip():
            return resp
    raise LLMQueryError(f"LLM returned empty text {tries} times for query: {query[:60]!r}")


# --------------------------------------------------------------------------- #
# Core episode primitive.                                                       #
# --------------------------------------------------------------------------- #
def _step(lr, qtext, difficulty, *, q_table, action_space, heuristic_fn,
          reward_config, reward_override, update_q):
    """Run one interaction for learner `lr` on `qtext`.

    Routing: if `q_table` is given, RL/heuristic gating over `action_space`;
    else pure `heuristic_fn`. Q-table is updated only when `update_q` is True
    (training); evaluation passes update_q=False (frozen policy). Returns a dict
    row with reward and the six component scores plus the SEN-match flag.
    """
    classification = _classify_cached(qtext)
    sentiment = _sentiment_cached(qtext)
    state = TutoringState(knowledge_level=lr.current_state.knowledge_level,
                          emotional_state=sentiment.emotional_state,
                          learner_type=lr.learner_profile.learner_type)
    if q_table is not None:
        strat, basis = _route(state, classification, q_table, action_space,
                              heuristic_fn, MIN_VISITS_FOR_CONFIDENCE)
    else:
        strat, basis = heuristic_fn(state, classification), "heuristic"
    resp = _respond_nonempty(get_agent_for_strategy(strat), qtext, lr.learner_profile)
    val = EthicalAgent().validate(resp, lr.learner_profile)
    if not val.approved and val.final_text and val.final_text.strip():
        resp.text = val.final_text
    pre, post = lr.process_response(resp, difficulty=difficulty)
    reward, comp = calculate_theory_grounded_reward(
        response=resp, learner_profile=lr.learner_profile,
        knowledge_level=state.knowledge_level, pre_state=pre, post_state=post,
        config=reward_config)
    if reward_override is not None:
        reward = reward_override(reward, comp, pre, post)
    if update_q:
        update_q_value(state=state, action=strat, reward=reward, q_table=q_table)
    row = {"reward": reward, "decision_basis": basis,
           "sen_match": int(strat.value == f"{lr.learner_profile.learner_type.value}_specialized")}
    row.update(comp.as_dict())
    return row


def scalar_reward_lg(reward, comp, pre, post):
    """Scalar reward = learning gain only (E4's scalar policy)."""
    return comp.learning_gain


# --------------------------------------------------------------------------- #
# Training (population round-robin) and per-learner evaluation.                 #
# --------------------------------------------------------------------------- #
def train_policy(population, ckname, *, action_space=ACTION_SPACE, heuristic_fn=heuristic_route,
                 reward_config=REWARD_CONFIG, reward_override=None,
                 episodes_per_learner=2, seed=GLOBAL_SEED):
    """Train one Q-table by online Q-learning over the population, round-robin.

    Each learner is persistent across rounds (its combined-dynamics reset keeps it
    off the ceiling). Checkpointed under `ckname`; a completed policy loads with
    zero API calls. Returns the frozen QLearningTable.
    """
    try:
        ck = load_checkpoint(ckname)
        print(f"    [{ckname}] policy loaded from checkpoint - 0 API calls.")
        return ck["q_table"]
    except FileNotFoundError:
        pass
    sp.set_all_seeds(seed)
    q_table = QLearningTable()
    q_table.initialise_all_entries(enumerate_all_states(), ACTION_SPACE)
    learners = {pl.learner_id: build_population_learner(pl) for pl in population}
    failures = 0
    for r in range(episodes_per_learner):
        for pl in population:
            lr = learners[pl.learner_id]
            try:
                _, qtext = lr.generate_query()  # sets lr._current_difficulty
                _step(lr, qtext, lr._current_difficulty, q_table=q_table,
                      action_space=action_space, heuristic_fn=heuristic_fn,
                      reward_config=reward_config, reward_override=reward_override, update_q=True)
            except LLMQueryError as exc:
                failures += 1
                print(f"       train episode failed (learner {pl.learner_id}): {exc}")
    save_checkpoint(ckname, {"q_table": q_table}, label=f"{ckname}: trained, {failures} failures")
    print(f"    [{ckname}] trained over population ({episodes_per_learner}/learner) - saved.")
    return q_table


def eval_condition(population, queries_by_learner, ckname, *, q_table=None,
                   action_space=ACTION_SPACE, heuristic_fn=heuristic_route,
                   reward_config=REWARD_CONFIG, base_seed=GLOBAL_SEED + 7):
    """Evaluate one condition on every learner's fixed held-out queries (no Q-update).

    Returns a per-learner DataFrame (one row per learner: learner_type and the mean
    reward / sen_compliance / learning_gain / sen_match over that learner's queries).
    Resume-guarded: a completed evaluation loads from checkpoint with 0 API calls.
    """
    target = len(population)
    rows, done = [], set()
    # Resume-aware: load any existing per-learner rows and continue the REST.
    # Only treat the checkpoint as complete when it already has every learner,
    # so an interrupted condition finishes correctly instead of being mistaken
    # for done (which would silently drop learners from the paired test).
    try:
        prev = load_checkpoint(ckname)["per_learner"]
        rows = prev.to_dict("records")
        done = set(prev["learner_id"])
        if len(done) >= target:
            print(f"    [{ckname}] eval loaded from checkpoint ({len(done)} learners) - 0 API calls.")
            return prev
        print(f"    [{ckname}] resuming eval: {len(done)}/{target} learners already done.")
    except FileNotFoundError:
        pass
    failures = 0
    for i, pl in enumerate(population):
        if pl.learner_id in done:
            continue
        lr = build_population_learner(pl)
        recs = []
        try:
            for e, (qtext, d) in enumerate(queries_by_learner[pl.learner_id]):
                sp.set_all_seeds(base_seed + pl.learner_id * 100 + e)
                recs.append(_step(lr, qtext, d, q_table=q_table, action_space=action_space,
                                  heuristic_fn=heuristic_fn, reward_config=reward_config,
                                  reward_override=None, update_q=False))
        except LLMQueryError as exc:
            failures += 1
            print(f"       eval failed (learner {pl.learner_id}): {exc}")
            continue
        rdf = pd.DataFrame(recs)
        rows.append({"learner_id": pl.learner_id, "learner_type": pl.learner_type.value,
                     "reward": rdf["reward"].mean(), "sen_compliance": rdf["sen_compliance"].mean(),
                     "learning_gain": rdf["learning_gain"].mean(), "sen_match": rdf["sen_match"].mean()})
        if len(rows) % 15 == 0 or i == len(population) - 1:
            save_checkpoint(ckname, {"per_learner": pd.DataFrame(rows)},
                            label=f"{ckname}: {len(rows)}/{target} learners")
            print(f"    [{ckname}] {len(rows)}/{target} learners done")
    df = pd.DataFrame(rows)
    if len(df) >= target:
        save_checkpoint(ckname, {"per_learner": df}, label=f"{ckname}: {len(df)} learners complete")
    else:
        print(f"    [{ckname}] {len(df)}/{target} learners, {failures} failure(s) - re-run to finish.")
    return df


def build_queries(population, k, seed):
    """Fixed per-learner held-out queries: {learner_id: [(qtext, difficulty), ...]}.

    Generated by each learner's own (combined-dynamics) generate_query so the query
    difficulty mix matches the learner, and identical across conditions (paired)."""
    out = {}
    for pl in population:
        sp.set_all_seeds(seed + pl.learner_id)
        probe = build_population_learner(pl)
        qs = []
        for _ in range(k):
            _, qtext = probe.generate_query()
            qs.append((qtext, probe._current_difficulty))
        out[pl.learner_id] = qs
    return out


# --------------------------------------------------------------------------- #
# Statistics (paired, across learners).                                         #
# --------------------------------------------------------------------------- #
def _paired_p(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return float("nan")
    try:
        return wilcoxon(a, b).pvalue
    except ValueError:
        return float("nan")


def _matched_rbc(a, b):
    from scipy.stats import rankdata
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def _rbc_ci(a, b, n_boot=10000, seed=42):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = [_matched_rbc(s := d[rng.integers(0, d.size, d.size)], np.zeros_like(s)) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def paired_report(df_a, df_b, metric, label_a, label_b):
    """Per-type and pooled paired comparison of `metric` between two per-learner
    DataFrames aligned by learner_id. Returns a rows list for a results table."""
    a = df_a.set_index("learner_id"); b = df_b.set_index("learner_id")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    rows = []
    for grp in ["asd", "dyslexia", "adhd", "ALL"]:
        mask = (a["learner_type"] == grp) if grp != "ALL" else np.ones(len(a), bool)
        va, vb = a.loc[mask, metric].values, b.loc[mask, metric].values
        p = _paired_p(va, vb); r = _matched_rbc(va, vb); lo, hi = _rbc_ci(va, vb)
        rows.append({"group": grp, "n": int(mask.sum()), "metric": metric,
                     label_a: round(float(va.mean()), 4), label_b: round(float(vb.mean()), 4),
                     "delta": round(float(va.mean() - vb.mean()), 4),
                     "p": None if p != p else round(float(p), 4),
                     "r": round(r, 3), "ci95": f"[{lo:+.3f}, {hi:+.3f}]",
                     "sig": bool(p == p and p < 0.05)})
    return rows


# --------------------------------------------------------------------------- #
# Main.                                                                         #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="R4 online: E1/E2/E4 across the learner population.")
    ap.add_argument("--experiments", nargs="+", default=["E1", "E2", "E4"], choices=["E1", "E2", "E4"])
    ap.add_argument("--n-per-type", type=int, default=30)
    ap.add_argument("--eval-k", type=int, default=5, help="held-out episodes per learner")
    ap.add_argument("--train-per-learner", type=int, default=2, help="training episodes per learner per policy")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    sp.bootstrap(with_llm_client=not args.no_llm, verbose=True)
    population = sample_population(args.n_per_type, seed=GLOBAL_SEED)
    tag = f"pop{args.n_per_type}"
    queries = build_queries(population, args.eval_k, seed=GLOBAL_SEED + 2024)
    print(f"\nPopulation: {len(population)} learners ({args.n_per_type}/type); "
          f"held-out {args.eval_k} queries/learner. Experiments: {args.experiments}")

    all_tables = {}

    if "E1" in args.experiments:
        print(f"\n{'='*64}\nE1 - SEN-specialist vs generalist agents (heuristic routing)\n{'='*64}")
        spec = eval_condition(population, queries, f"r4_e1_specialist_{tag}",
                              q_table=None, action_space=ACTION_SPACE, heuristic_fn=heuristic_route)
        gen = eval_condition(population, queries, f"r4_e1_generic_{tag}",
                             q_table=None, action_space=GENERIC_ACTION_SPACE, heuristic_fn=generic_heuristic_route)
        all_tables["E1_sen_compliance"] = paired_report(spec, gen, "sen_compliance", "specialist", "generic")

    if "E2" in args.experiments:
        print(f"\n{'='*64}\nE2 - RL router vs learner-aware heuristic (full agent set)\n{'='*64}")
        q_rl = train_policy(population, f"r4_e2_rlpolicy_{tag}", episodes_per_learner=args.train_per_learner)
        rl = eval_condition(population, queries, f"r4_e2_rl_eval_{tag}",
                            q_table=q_rl, action_space=ACTION_SPACE, heuristic_fn=heuristic_route)
        heur = eval_condition(population, queries, f"r4_e2_heuristic_eval_{tag}",
                              q_table=None, action_space=ACTION_SPACE, heuristic_fn=heuristic_route)
        all_tables["E2_reward"] = paired_report(rl, heur, "reward", "rl", "heuristic")

    if "E4" in args.experiments:
        print(f"\n{'='*64}\nE4 - six-component vs scalar reward (across population)\n{'='*64}")
        q_multi = train_policy(population, f"r4_e4_multidim_{tag}", episodes_per_learner=args.train_per_learner)
        q_scalar = train_policy(population, f"r4_e4_scalar_{tag}", episodes_per_learner=args.train_per_learner,
                                reward_override=scalar_reward_lg)
        multi = eval_condition(population, queries, f"r4_e4_multidim_eval_{tag}",
                               q_table=q_multi, action_space=ACTION_SPACE, heuristic_fn=heuristic_route)
        scalar = eval_condition(population, queries, f"r4_e4_scalar_eval_{tag}",
                                q_table=q_scalar, action_space=ACTION_SPACE, heuristic_fn=heuristic_route)
        all_tables["E4_learning_gain"] = paired_report(multi, scalar, "learning_gain", "multidim", "scalar")

    print(f"\n{'='*64}\nR4 ONLINE RESULTS (paired across learners)\n{'='*64}")
    frames = []
    for name, rows in all_tables.items():
        df = pd.DataFrame(rows); df.insert(0, "experiment", name)
        print(f"\n{name}:"); print(df.drop(columns=["experiment"]).to_string(index=False))
        frames.append(df)
    if frames:
        out = sp.PATHS["outputs"] / "r4_online_results.csv"
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
        print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
