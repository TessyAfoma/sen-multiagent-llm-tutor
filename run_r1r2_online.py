#!/usr/bin/env python3
"""run_r1r2_online.py - R1 (exploration/bandit routing baselines) and R2 (multi-step RL).

Compares alternative routing policies against the submitted confidence-gated greedy
router (Q1/Q2), on the frozen R4 learner environment (combined dynamics, 90-learner
population). Policies: epsilon-greedy, UCB1, Thompson (Beta), LinUCB (R1); and a
TD(gamma>0) multi-step learner (R2). Outcome = per-learner mean reward, compared to
the submitted greedy baseline by paired Wilcoxon across learners (per SEN type and
pooled), with rank-biserial effect size and bootstrap 95% CI.

Baseline: the submitted greedy router's per-learner reward is reused from R4's E2
evaluation (checkpoint `r4_e2_rl_eval_pop30`) - the SAME population and the SAME
held-out queries - so comparisons are paired and fair without recomputing it.

Efficiency: responses are cached by (learner_id, query, strategy) and persisted, so
(a) each distinct routing decision costs one LLM response across all policies and
resumes, and (b) the response is held fixed for a given decision, isolating the
routing effect from LLM sampling noise. Query classification/sentiment are cached
too. Everything is checkpointed and resumable.

Usage:
    conda activate ai_env
    python run_r1r2_online.py                         # all policies
    python run_r1r2_online.py --policies epsilon_greedy ucb1
    python run_r1r2_online.py --n-per-type 20 --eval-k 4
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def load_dotenv(path: str = ".env") -> None:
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
    AgentResponse, TutoringState, TutoringStrategy, ACTION_SPACE, GLOBAL_SEED, LLMQueryError,
    EthicalAgent, classify_query, infer_emotional_state, get_agent_for_strategy,
    calculate_theory_grounded_reward, save_checkpoint, load_checkpoint,
)
from r4_population import sample_population, build_population_learner
from r1r2_routing import make_policy

# -- policy roster (name -> kwargs). Default comparison set. ---------------------
POLICY_SPECS = {
    "epsilon_greedy": {"epsilon": 0.1},
    "ucb1": {"c": 1.0},
    "thompson": {},
    "linucb": {"alpha": 1.0},
    "td": {"gamma": 0.5, "alpha": 0.3, "epsilon": 0.1},  # R2 multi-step
}

_CLASSIFY_CACHE: dict = {}
_SENTIMENT_CACHE: dict = {}
_RESP_CACHE: dict = {}          # (learner_id, qtext, strategy_value) -> validated text
_RESP_CACHE_CK = "r1r2_response_cache"


def _classify_cached(qtext):
    if qtext not in _CLASSIFY_CACHE:
        _CLASSIFY_CACHE[qtext] = classify_query(qtext)
    return _CLASSIFY_CACHE[qtext]


def _sentiment_cached(qtext):
    if qtext not in _SENTIMENT_CACHE:
        _SENTIMENT_CACHE[qtext] = infer_emotional_state(qtext)
    return _SENTIMENT_CACHE[qtext]


def _respond_nonempty(agent, query, learner_profile, tries=6):
    for _ in range(tries):
        resp = agent.respond(query=query, learner_profile=learner_profile)
        if resp.text and resp.text.strip():
            return resp
    raise LLMQueryError(f"LLM returned empty text {tries} times for query: {query[:60]!r}")


def _response_text(learner_id, qtext, strategy, learner_profile):
    """Validated response text for (learner, query, strategy), cached + persisted.

    One LLM response per distinct routing decision, shared across policies and
    resumes, and held fixed so policy comparisons are not confounded by sampling.
    """
    key = (learner_id, qtext, strategy.value)
    if key in _RESP_CACHE:
        return _RESP_CACHE[key]
    resp = _respond_nonempty(get_agent_for_strategy(strategy), qtext, learner_profile)
    val = EthicalAgent().validate(resp, learner_profile)
    text = val.final_text if (not val.approved and val.final_text and val.final_text.strip()) else resp.text
    _RESP_CACHE[key] = text
    return text


def _state_for(lr, qtext):
    """Build the TutoringState for a learner on a query (cached classify/sentiment)."""
    sentiment = _sentiment_cached(qtext)
    return TutoringState(knowledge_level=lr.current_state.knowledge_level,
                         emotional_state=sentiment.emotional_state,
                         learner_type=lr.learner_profile.learner_type)


def _reward_for(lr, qtext, difficulty, text):
    """Apply the (cached-text) response to the learner and compute the reward."""
    pre, post = lr.process_response(AgentResponse(
        text=text, agent_name="r1r2", strategy_used=TutoringStrategy.PEDAGOGICAL, latency_seconds=0.0),
        difficulty=difficulty)
    reward, _ = calculate_theory_grounded_reward(
        response=AgentResponse(text=text, agent_name="r1r2",
                               strategy_used=TutoringStrategy.PEDAGOGICAL, latency_seconds=0.0),
        learner_profile=lr.learner_profile, knowledge_level=pre.knowledge_level,
        pre_state=pre, post_state=post)
    return reward


def build_queries(population, k, seed):
    """Fixed per-learner held-out queries (identical to R4, so paired with E2 baseline)."""
    out = {}
    for pl in population:
        sp.set_all_seeds(seed + pl.learner_id)
        probe = build_population_learner(pl)
        out[pl.learner_id] = [(probe.generate_query()[1], probe._current_difficulty) for _ in range(k)]
    return out


def train_policy(policy, population, *, train_steps, train_rounds, seed):
    """Train `policy` over the population as per-learner session trajectories.

    Each learner runs a session of `train_steps` episodes (a trajectory, so the TD
    policy sees (s, a, r, s')); repeated `train_rounds` times, round-robin. Uses the
    response cache, so training reuses responses already seen in other policies/runs.
    """
    rng = np.random.default_rng(seed)
    for _ in range(train_rounds):
        for pl in population:
            lr = build_population_learner(pl)
            prev = None  # (state, action, reward) awaiting its next_state
            for e in range(train_steps):
                sp.set_all_seeds(seed + pl.learner_id * 1000 + e)
                _, qtext = lr.generate_query()
                state = _state_for(lr, qtext)
                if prev is not None:
                    ps, pa, pr = prev
                    policy.update(ps, pa, pr, next_state=state)
                try:
                    action = policy.select(state, rng)
                    text = _response_text(pl.learner_id, qtext, action, lr.learner_profile)
                except LLMQueryError:
                    prev = None
                    continue
                reward = _reward_for(lr, qtext, lr._current_difficulty, text)
                prev = (state, action, reward)
            if prev is not None:  # terminal step of the session
                ps, pa, pr = prev
                policy.update(ps, pa, pr, next_state=None)


def eval_policy(policy, population, queries, ckname, *, base_seed):
    """Greedy per-learner evaluation of a trained policy on the held-out queries.

    Returns a per-learner DataFrame (learner_id, learner_type, mean reward).
    Resume-aware: completes an interrupted condition rather than treating a partial
    checkpoint as done.
    """
    target = len(population)
    rows, done = [], set()
    try:
        prev = load_checkpoint(ckname)["per_learner"]
        rows = prev.to_dict("records"); done = set(prev["learner_id"])
        if len(done) >= target:
            print(f"    [{ckname}] loaded ({len(done)}) - 0 new calls.")
            return prev
        print(f"    [{ckname}] resuming: {len(done)}/{target} done.")
    except FileNotFoundError:
        pass
    failures = 0
    for i, pl in enumerate(population):
        if pl.learner_id in done:
            continue
        lr = build_population_learner(pl)
        rs = []
        try:
            for e, (qtext, d) in enumerate(queries[pl.learner_id]):
                sp.set_all_seeds(base_seed + pl.learner_id * 100 + e)
                state = _state_for(lr, qtext)
                action = policy.greedy(state)
                text = _response_text(pl.learner_id, qtext, action, lr.learner_profile)
                rs.append(_reward_for(lr, qtext, d, text))
        except LLMQueryError as exc:
            failures += 1
            print(f"       eval failed (learner {pl.learner_id}): {exc}")
            continue
        rows.append({"learner_id": pl.learner_id, "learner_type": pl.learner_type.value,
                     "reward": float(np.mean(rs))})
        if len(rows) % 15 == 0 or i == len(population) - 1:
            save_checkpoint(ckname, {"per_learner": pd.DataFrame(rows)}, label=f"{ckname}:{len(rows)}")
            _save_resp_cache()
            print(f"    [{ckname}] {len(rows)}/{target} learners done")
    df = pd.DataFrame(rows)
    if len(df) >= target:
        save_checkpoint(ckname, {"per_learner": df}, label=f"{ckname} complete")
    return df


def _save_resp_cache():
    try:
        save_checkpoint(_RESP_CACHE_CK, {"cache": _RESP_CACHE}, label=f"{len(_RESP_CACHE)} responses")
    except Exception as exc:
        print(f"    (response-cache save note: {type(exc).__name__})")


def _load_resp_cache():
    try:
        _RESP_CACHE.update(load_checkpoint(_RESP_CACHE_CK)["cache"])
        print(f"Loaded response cache: {len(_RESP_CACHE)} entries.")
    except FileNotFoundError:
        pass


# -- paired stats (across learners), same method as run_r3_online.py and run_r4_online.py --
def _p(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return float("nan")
    try:
        return wilcoxon(a, b).pvalue
    except ValueError:
        return float("nan")


def _rbc(a, b):
    from scipy.stats import rankdata
    d = np.asarray(a, float) - np.asarray(b, float); d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def _ci(a, b, n_boot=10000, seed=42):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = [_rbc(s := d[rng.integers(0, d.size, d.size)], np.zeros_like(s)) for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); return float(lo), float(hi)


def compare(policy_df, baseline_df, policy_label):
    """Per-type and pooled paired comparison of policy vs baseline mean reward."""
    a = policy_df.set_index("learner_id"); b = baseline_df.set_index("learner_id")
    common = a.index.intersection(b.index); a, b = a.loc[common], b.loc[common]
    rows = []
    for grp in ["asd", "dyslexia", "adhd", "ALL"]:
        m = (a["learner_type"] == grp) if grp != "ALL" else np.ones(len(a), bool)
        va, vb = a.loc[m, "reward"].values, b.loc[m, "reward"].values
        p = _p(va, vb); r = _rbc(va, vb); lo, hi = _ci(va, vb)
        rows.append({"policy": policy_label, "group": grp, "n": int(m.sum()),
                     "policy_reward": round(float(va.mean()), 4), "baseline_reward": round(float(vb.mean()), 4),
                     "delta": round(float(va.mean() - vb.mean()), 4),
                     "p": None if p != p else round(float(p), 4), "r": round(r, 3),
                     "ci95": f"[{lo:+.3f}, {hi:+.3f}]", "sig": bool(p == p and p < 0.05)})
    return rows


def main():
    ap = argparse.ArgumentParser(description="R1/R2 routing-policy comparison on the population.")
    ap.add_argument("--policies", nargs="+", default=list(POLICY_SPECS), choices=list(POLICY_SPECS))
    ap.add_argument("--n-per-type", type=int, default=30)
    ap.add_argument("--eval-k", type=int, default=5)
    ap.add_argument("--train-steps", type=int, default=5)
    ap.add_argument("--train-rounds", type=int, default=2)
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    sp.bootstrap(with_llm_client=not args.no_llm, verbose=True)
    _load_resp_cache()
    population = sample_population(args.n_per_type, seed=GLOBAL_SEED)
    tag = f"pop{args.n_per_type}"
    queries = build_queries(population, args.eval_k, seed=GLOBAL_SEED + 2024)

    # Baseline = submitted greedy router's per-learner reward from R4 E2 (same queries).
    try:
        baseline = load_checkpoint(f"r4_e2_rl_eval_{tag}")["per_learner"]
        print(f"Baseline (submitted greedy router) loaded from R4 E2: {len(baseline)} learners.")
    except FileNotFoundError:
        print("WARNING: R4 E2 baseline checkpoint not found; run R4 E2 first (run_r4_online.py).")
        return

    all_rows = []
    for name in args.policies:
        print(f"\n{'='*64}\n{name} (R2 multi-step)\n{'='*64}" if name == "td"
              else f"\n{'='*64}\n{name}\n{'='*64}")
        eval_ck = f"r1r2_{name}_eval_{tag}"
        try:
            pol_df = load_checkpoint(eval_ck)["per_learner"]
            if len(pol_df) >= len(population):
                print(f"    [{eval_ck}] loaded ({len(pol_df)}) - 0 new calls.")
            else:
                raise FileNotFoundError
        except FileNotFoundError:
            policy = make_policy(name, **POLICY_SPECS[name])
            print(f"    training {name} over population ...")
            train_policy(policy, population, train_steps=args.train_steps,
                         train_rounds=args.train_rounds, seed=GLOBAL_SEED)
            _save_resp_cache()
            print(f"    evaluating {name} ...")
            pol_df = eval_policy(policy, population, queries, eval_ck, base_seed=GLOBAL_SEED + 7)
        all_rows += compare(pol_df, baseline, name)

    res = pd.DataFrame(all_rows)
    print(f"\n{'='*64}\nR1/R2 RESULTS - routing policies vs submitted greedy (paired reward)\n{'='*64}")
    for name in args.policies:
        print(f"\n{name}:")
        print(res[res.policy == name].drop(columns=["policy"]).to_string(index=False))
    out = sp.PATHS["outputs"] / "r1r2_online_results.csv"
    res.to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
