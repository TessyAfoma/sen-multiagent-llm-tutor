#!/usr/bin/env python3
"""run_r3_online.py - R3 online re-runs of E4 and E3 under the saturation remedies.

Re-runs the two reward-design experiments from Notebook 4 - E4 (six-component vs
scalar reward, trained then compared on held-out sessions) and E3 (leave-one-
reward-component-out sweep) - under each R3 saturation-remedy configuration, and
reports whether, with outcome variance restored, the six-component reward now
separates from the scalar reward.

It reuses Notebook 4's harness verbatim except for one surgical change: learners
are built through ``r3_saturation.make_learner_factory(config)`` instead of the
bare ``SimulatedLearner``. Query difficulty is threaded through the held-out
evaluation so the difficulty-scaled remedy is applied there too.

Design choices that protect quota and the frozen baseline
--------------------------------------------------------
* The as-submitted baseline is NOT recomputed. Its existing checkpoints
  (``e4_multidimensional_150ep``, ``e4_stage_scalar_policy_150ep``,
  ``e4_stage2_eval_30sess``, ``sweep_*_30ep``) are loaded for comparison.
* Every remedy condition writes a config-tagged checkpoint (e.g.
  ``e4_multidimensional_150ep_harder``), so nothing collides with the baseline
  and a re-run skips any completed condition with zero API calls - a quota
  ceiling mid-run just means running the script again to resume.
* Episode counts match Notebook 4 exactly, so remedy numbers are directly
  comparable to the submitted baseline.

Usage
-----
    conda activate ai_env
    # put OPENROUTER_API_KEY=sk-or-... in publication_prep_revision/.env
    python run_r3_online.py                      # default: harder, combined
    python run_r3_online.py --configs harder combined reset cap
    python run_r3_online.py --configs harder     # single config

Outputs
-------
* Per-config result tables printed to the terminal as each finishes.
* ``outputs/r3_online_results.csv``  - E4 separation + E3 top-contributor per config.
* ``figures/r3_online_e4_separation.png`` - E4 learning-gain: multidim vs scalar per config.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# 0. Environment: load .env (key = value lines) before importing the pipeline, #
#    which reads OPENROUTER_API_KEY from os.environ at client-build time.       #
# --------------------------------------------------------------------------- #
def load_dotenv(path: str = ".env") -> None:
    """Load simple KEY=VALUE lines from a .env file into os.environ.

    Minimal, dependency-free parser: ignores blank lines and comments, strips
    surrounding quotes, and never overwrites a variable already set in the
    environment (an explicit shell export wins).

    Parameters
    ----------
    path : str
        Path to the .env file. Missing file is a no-op.
    """
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv()

import sen_pipeline as sp  # noqa: E402  (import after .env load, by design)
from sen_pipeline import (  # noqa: E402
    LearnerType, TutoringState, QLearningTable, RewardConfig, EthicalAgent,
    ACTION_SPACE, REWARD_CONFIG, GLOBAL_SEED, MIN_VISITS_FOR_CONFIDENCE, LLMQueryError,
    classify_query, infer_emotional_state, heuristic_route, get_agent_for_strategy,
    select_action, calculate_theory_grounded_reward, update_q_value, enumerate_all_states,
    save_checkpoint, load_checkpoint, checkpoint_is_complete,
)
from r3_saturation import (  # noqa: E402
    R3Config, BASELINE, RESET_ONLY, CAP_ONLY, HARDER_ONLY, COMBINED, make_learner_factory,
)

# Episode counts - identical to Notebook 4's harness so numbers are comparable.
E4_EPISODES_PER_TYPE = 50       # -> 150 training episodes per policy
SWEEP_EPISODES_PER_TYPE = 10    # -> 30 episodes per E3 condition
EVAL_SESSIONS_PER_TYPE = 10     # -> 30 held-out sessions
EVAL_EPISODES_PER_SESSION = 5
EVAL_SEED = 2024                # held-out seed, disjoint from training (GLOBAL_SEED=42)

_PROC = ["cognitive_load", "scaffolding", "zpd", "engagement", "sen_compliance"]
_COMPONENTS = ["learning_gain"] + _PROC

CONFIG_BY_NAME = {"baseline": BASELINE, "reset": RESET_ONLY, "cap": CAP_ONLY,
                  "harder": HARDER_ONLY, "combined": COMBINED}


def _profiles() -> dict:
    """Map LearnerType -> profile, from the globals bootstrap() populated."""
    return {LearnerType.ASD: sp.ASD_PROFILE,
            LearnerType.DYSLEXIA: sp.DYSLEXIA_PROFILE,
            LearnerType.ADHD: sp.ADHD_PROFILE}


_LEARNER_ORDER = (LearnerType.ASD, LearnerType.DYSLEXIA, LearnerType.ADHD)


# --------------------------------------------------------------------------- #
# 1. Training harness (Notebook 4 cell 5), with the learner factory injected.  #
# --------------------------------------------------------------------------- #
def _respond_nonempty(agent, query, learner_profile, tries=6):
    """Call agent.respond() until it returns non-empty text (bounded retries).

    OpenRouter's small model occasionally returns an empty completion - a valid
    HTTP response whose stripped content is '' - which is not an LLMQueryError and
    which the downstream cognitive-load estimator rejects with a ValueError. An
    empty completion is a failed generation (a real tutor never sends an empty
    message), so we re-request; temperature 0.7 makes a repeat almost always
    differ. After `tries` consecutive empties we raise LLMQueryError, which
    run_condition() and run_paired_eval() already handle as a logged failure
    rather than a crash.
    """
    for _ in range(tries):
        resp = agent.respond(query=query, learner_profile=learner_profile)
        if resp.text and resp.text.strip():
            return resp
    raise LLMQueryError(f"LLM returned empty text {tries} times for query: {query[:60]!r}")


def experiment_episode(learner, q_table, *, reward_config, reward_override, confidence_threshold):
    """Run one training episode: query -> route -> respond -> validate -> reward
    -> Q-update, returning a dict row. Isolated from INTERACTION_LOGGER.

    Identical to Notebook 4's experiment_episode for the E3/E4 path (full action
    space, standard heuristic). The learner is an R3SimulatedLearner, so
    generate_query() sets its query difficulty and process_response() consumes it.
    """
    _, query = learner.generate_query()
    classification = classify_query(query)
    sentiment = infer_emotional_state(query)
    state = TutoringState(knowledge_level=learner.current_state.knowledge_level,
                          emotional_state=sentiment.emotional_state,
                          learner_type=learner.learner_profile.learner_type)
    q_values = {a: q_table.get_q_value(state, a) for a in ACTION_SPACE}
    best = max(q_values, key=q_values.get)
    if q_table.get_visit_count(state, best) >= confidence_threshold:
        strategy, basis = best, "rl_policy"
    else:
        strategy, basis = heuristic_route(state, classification), "heuristic"
    agent = get_agent_for_strategy(strategy)
    response = _respond_nonempty(agent, query, learner.learner_profile)
    validation = EthicalAgent().validate(response, learner.learner_profile)
    if not validation.approved and validation.final_text and validation.final_text.strip():
        response.text = validation.final_text
    pre, post = learner.process_response(response)
    reward, components = calculate_theory_grounded_reward(
        response=response, learner_profile=learner.learner_profile,
        knowledge_level=state.knowledge_level, pre_state=pre, post_state=post,
        config=reward_config)
    if reward_override is not None:
        reward = reward_override(reward, components, pre, post)
    q_after = update_q_value(state=state, action=strategy, reward=reward, q_table=q_table)
    row = {"learner_type": learner.learner_profile.learner_type.value,
           "selected_strategy": strategy.value, "decision_basis": basis,
           "reward": reward, "q_value_after": q_after,
           "pre_confidence": pre.confidence, "post_confidence": post.confidence}
    row.update(components.as_dict())
    return row


def run_condition(name, episodes_per_type, learner_factory, *, reward_config=REWARD_CONFIG,
                  reward_override=None, seed=GLOBAL_SEED,
                  confidence_threshold=MIN_VISITS_FOR_CONFIDENCE):
    """Run one experimental condition (three learner types, round-robin),
    resume-guarded and checkpointed under `name`. Returns (episode_log_df, q_table).

    Mirrors Notebook 4's run_condition, but builds learners via `learner_factory`
    (so the R3 remedy applies) rather than a bare SimulatedLearner.
    """
    target = episodes_per_type * 3
    if checkpoint_is_complete(name, expected_episodes=target):
        ck = load_checkpoint(name)
        print(f"    [{name}] loaded from checkpoint - {len(ck['episode_log'])} episodes, 0 API calls.")
        return ck["episode_log"], ck["q_table"]

    sp.set_all_seeds(seed)
    q_table = QLearningTable()
    q_table.initialise_all_entries(enumerate_all_states(), ACTION_SPACE)
    learners = {lt: learner_factory(p) for lt, p in _profiles().items()}
    rows, failures, eid = [], [], 0
    for _ in range(episodes_per_type):
        for lt in _LEARNER_ORDER:
            eid += 1
            try:
                rec = experiment_episode(
                    learners[lt], q_table, reward_config=reward_config,
                    reward_override=reward_override, confidence_threshold=confidence_threshold)
                rec["episode_id"] = eid
                rows.append(rec)
            except LLMQueryError as exc:
                failures.append({"episode_id": eid, "learner_type": lt.value, "error": str(exc)})
                print(f"       episode {eid} ({lt.value}) failed: {exc}")
    df = pd.DataFrame(rows)
    if len(failures) == 0 and len(rows) == target:
        save_checkpoint(name, {"episode_log": df, "q_table": q_table},
                        label=f"{name}: {len(rows)} episodes, seed={seed}")
        print(f"    [{name}] {len(rows)} episodes complete - checkpoint saved.")
    else:
        print(f"    [{name}] {len(rows)}/{target} episodes, {len(failures)} failure(s) - "
              f"NOT saved (usually OpenRouter quota; re-run to resume).")
    return df, q_table


def scalar_reward_lg(reward, components, pre, post):
    """Scalar reward = measured learning gain only (the methodology decision):
    discard the five theory/process dimensions, keep just the outcome signal."""
    return components.learning_gain


# --------------------------------------------------------------------------- #
# 2. Held-out paired evaluation (Notebook 4 cells 13-14), difficulty-threaded. #
# --------------------------------------------------------------------------- #
def build_eval_sessions(n_per_type, ep_per_session, seed, learner_factory):
    """Fixed held-out sessions, reproducible and identical for both policies.

    Each session stores its queries AND the difficulty the R3 probe assigned to
    each (0.0 for non-difficulty configs), so evaluate_session can reapply the
    difficulty-scaled update on the held-out set.
    """
    sp.set_all_seeds(seed)
    sessions, sid = [], 0
    for lt, prof in ((LearnerType.ASD, sp.ASD_PROFILE), (LearnerType.DYSLEXIA, sp.DYSLEXIA_PROFILE),
                     (LearnerType.ADHD, sp.ADHD_PROFILE)):
        for _ in range(n_per_type):
            sid += 1
            probe = learner_factory(prof)
            queries = []
            for _ in range(ep_per_session):
                _, qtext = probe.generate_query()
                queries.append((qtext, probe._current_difficulty))
            sessions.append({"session_id": sid, "learner_type": lt.value,
                             "profile": prof, "queries": queries})
    return sessions


def evaluate_session(q_table, session, base_seed, learner_factory):
    """Run one session on a FROZEN policy (no Q-update). Per-episode reseeding
    matches the learner's stochastic reaction across the two policies. Difficulty
    stored with each query is passed into the learner update."""
    lr = learner_factory(session["profile"])
    cum_lg, sen_matches = 0.0, []
    proc = {k: [] for k in _PROC}
    for e, (qtext, difficulty) in enumerate(session["queries"]):
        sp.set_all_seeds(base_seed + session["session_id"] * 100 + e)
        classification = classify_query(qtext)
        sentiment = infer_emotional_state(qtext)
        state = TutoringState(knowledge_level=lr.current_state.knowledge_level,
                              emotional_state=sentiment.emotional_state,
                              learner_type=lr.learner_profile.learner_type)
        strat, _ = select_action(state, classification, q_table=q_table)  # frozen: read-only
        resp = _respond_nonempty(get_agent_for_strategy(strat), qtext, lr.learner_profile)
        val = EthicalAgent().validate(resp, lr.learner_profile)
        if not val.approved and val.final_text and val.final_text.strip():
            resp.text = val.final_text
        pre, post = lr.process_response(resp, difficulty=difficulty)
        _, comp = calculate_theory_grounded_reward(
            response=resp, learner_profile=lr.learner_profile,
            knowledge_level=state.knowledge_level, pre_state=pre, post_state=post,
            config=REWARD_CONFIG)
        cum_lg += comp.learning_gain
        sen_matches.append(int(strat.value == f"{lr.learner_profile.learner_type.value}_specialized"))
        for k in _PROC:
            proc[k].append(comp.as_dict()[k])
    row = {"session_id": session["session_id"], "learner_type": session["learner_type"],
           "cum_learning_gain": cum_lg, "sen_match_rate": float(np.mean(sen_matches))}
    row.update({f"mean_{k}": float(np.mean(v)) for k, v in proc.items()})
    return row


def run_paired_eval(qA, qB, sessions, base_seed, ckname, learner_factory):
    """Evaluate both policies on identical sessions, interleaved and resume-guarded."""
    try:
        ck = load_checkpoint(ckname)
        rowsA = ck["multidim"].to_dict("records"); rowsB = ck["scalar"].to_dict("records")
        done = {r["session_id"] for r in rowsA}
        print(f"    resuming eval: {len(done)}/{len(sessions)} sessions done.")
    except FileNotFoundError:
        rowsA, rowsB, done = [], [], set()
    for k, sess in enumerate(sessions):
        if sess["session_id"] in done:
            continue
        try:
            a = evaluate_session(qA, sess, base_seed, learner_factory)
            b = evaluate_session(qB, sess, base_seed, learner_factory)
        except LLMQueryError as exc:
            print(f"      session {sess['session_id']} failed: {exc}"); continue
        rowsA.append(a); rowsB.append(b)
        if (k + 1) % 6 == 0 or k == len(sessions) - 1:
            save_checkpoint(ckname, {"multidim": pd.DataFrame(rowsA), "scalar": pd.DataFrame(rowsB)},
                            label=f"{ckname}: {len(rowsA)}/{len(sessions)} sessions")
    return pd.DataFrame(rowsA), pd.DataFrame(rowsB)


# -- paired statistics (Notebook 4 cell 14) --------------------------------- #
def _paired_p(a, b):
    """Wilcoxon signed-rank p-value for paired a, b; NaN if all pairs tie."""
    from scipy.stats import wilcoxon
    a = np.asarray(a, float); b = np.asarray(b, float)
    if np.allclose(a, b):
        return float("nan")
    try:
        return wilcoxon(a, b).pvalue
    except ValueError:
        return float("nan")


def _matched_rbc(a, b):
    """Matched-pairs rank-biserial effect size for the Wilcoxon signed-rank test."""
    from scipy.stats import rankdata
    diff = np.asarray(a, float) - np.asarray(b, float)
    diff = diff[diff != 0]
    if diff.size == 0:
        return 0.0
    ranks = rankdata(np.abs(diff))
    w_pos, w_neg = ranks[diff > 0].sum(), ranks[diff < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def _rbc_ci(a, b, n_boot=10000, seed=42):
    """95% bootstrap CI for the matched-pairs rank-biserial effect size."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = [_matched_rbc(s := diff[rng.integers(0, diff.size, diff.size)], np.zeros_like(s))
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------------- #
# 3. Per-config experiment runners.                                            #
# --------------------------------------------------------------------------- #
def run_e4_for_config(config: R3Config):
    """Run (or load) E4 Stages 1-3 for one config; return a one-row result dict."""
    label = config.label
    tag = f"{E4_EPISODES_PER_TYPE * 3}ep"
    factory = make_learner_factory(config)
    is_base = (label == "baseline")
    suffix = "" if is_base else f"_{label}"

    print(f"  E4 [{label}] Stage 1 - train multidim and scalar policies")
    _, q_multi = run_condition(f"e4_multidimensional_{tag}{suffix}", E4_EPISODES_PER_TYPE, factory)
    _, q_scalar = run_condition(f"e4_stage_scalar_policy_{tag}{suffix}", E4_EPISODES_PER_TYPE,
                                factory, reward_override=scalar_reward_lg)

    print(f"  E4 [{label}] Stage 2 - held-out paired evaluation")
    sessions = build_eval_sessions(EVAL_SESSIONS_PER_TYPE, EVAL_EPISODES_PER_SESSION, EVAL_SEED, factory)
    eval_multi, eval_scalar = run_paired_eval(
        q_multi, q_scalar, sessions, base_seed=EVAL_SEED + 7,
        ckname=f"e4_stage2_eval_{EVAL_SESSIONS_PER_TYPE * 3}sess{suffix}", learner_factory=factory)

    a = eval_multi["cum_learning_gain"].values
    b = eval_scalar["cum_learning_gain"].values
    p = _paired_p(a, b); r = _matched_rbc(a, b); lo, hi = _rbc_ci(a, b)
    proc_lead = float(np.mean([eval_multi[f"mean_{k}"].mean() - eval_scalar[f"mean_{k}"].mean()
                               for k in _PROC]))
    sig = (p == p and p < 0.05)
    return {"config": label,
            "E4_multidim_lg": round(float(a.mean()), 4),
            "E4_scalar_lg": round(float(b.mean()), 4),
            "E4_delta_lg": round(float(a.mean() - b.mean()), 4),
            "E4_p": None if p != p else round(float(p), 4),
            "E4_rank_biserial": round(r, 3),
            "E4_ci95": f"[{lo:+.3f}, {hi:+.3f}]",
            "E4_separates": bool(sig),
            "E4_process_lead": round(proc_lead, 4)}


def run_e3_for_config(config: R3Config):
    """Run (or load) the E3 leave-one-out sweep for one config; return a result dict."""
    label = config.label
    tag = f"{SWEEP_EPISODES_PER_TYPE * 3}ep"
    factory = make_learner_factory(config)
    is_base = (label == "baseline")
    suffix = "" if is_base else f"_{label}"

    def cfg_without(component):
        """REWARD_CONFIG with `component` removed and the other five renormalised."""
        w = dict(REWARD_CONFIG.as_dict())
        w[component] = 0.0
        total = sum(w.values())
        w = {k: v / total for k, v in w.items()}
        return RewardConfig(**{f"{k}_weight": v for k, v in w.items()})

    print(f"  E3 [{label}] - full-reward reference + 6 leave-one-out conditions")
    full_df, _ = run_condition(f"sweep_full_reward_{tag}{suffix}", SWEEP_EPISODES_PER_TYPE, factory)
    base_metric = full_df["learning_gain"].mean()
    rows = []
    for comp in _COMPONENTS:
        df, _ = run_condition(f"sweep_without_{comp}_{tag}{suffix}", SWEEP_EPISODES_PER_TYPE,
                              factory, reward_config=cfg_without(comp))
        rows.append({"removed": comp, "mean_lg": df["learning_gain"].mean(),
                     "delta_vs_full": df["learning_gain"].mean() - base_metric})
    ranked = sorted(rows, key=lambda r: r["delta_vs_full"])  # most negative (biggest hurt) first
    top = ranked[0]
    return {"config": label,
            "E3_full_lg": round(float(base_metric), 4),
            "E3_top_component": top["removed"],
            "E3_top_delta": round(float(top["delta_vs_full"]), 4),
            "E3_max_abs_delta": round(float(max(abs(r["delta_vs_full"]) for r in rows)), 4)}


# --------------------------------------------------------------------------- #
# 4. Main.                                                                      #
# --------------------------------------------------------------------------- #
def main():
    """Parse args, bootstrap the pipeline, run E4+E3 per config, write outputs."""
    ap = argparse.ArgumentParser(description="R3 online E4/E3 re-runs under saturation remedies.")
    ap.add_argument("--configs", nargs="+", default=["harder", "combined"],
                    choices=list(CONFIG_BY_NAME),
                    help="Remedy configs to run (baseline is always loaded for comparison).")
    ap.add_argument("--no-llm", action="store_true",
                    help="Do not build the LLM client (only valid if every condition is cached).")
    args = ap.parse_args()

    # Bootstrap globals; build the client unless every needed condition is cached.
    sp.bootstrap(with_llm_client=not args.no_llm, verbose=True)

    run_labels = [c for c in args.configs if c != "baseline"]
    all_labels = ["baseline"] + run_labels

    e4_rows, e3_rows = [], []
    for label in all_labels:
        cfg = CONFIG_BY_NAME[label]
        print(f"\n{'=' * 68}\nCONFIG: {label}\n{'=' * 68}")
        e4_rows.append(run_e4_for_config(cfg))
        e3_rows.append(run_e3_for_config(cfg))

    e4_df = pd.DataFrame(e4_rows)
    e3_df = pd.DataFrame(e3_rows)
    merged = e4_df.merge(e3_df, on="config")

    print(f"\n{'=' * 68}\nR3 ONLINE RESULTS\n{'=' * 68}")
    print("\nE4 - does the six-component (multidim) reward separate from the scalar on")
    print("the reward-independent held-out outcome (cumulative learning gain)?")
    print(e4_df.to_string(index=False))
    print("\nE3 - component contribution (most negative delta = biggest contributor):")
    print(e3_df.to_string(index=False))

    out_csv = sp.PATHS["outputs"] / "r3_online_results.csv"
    merged.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

    # Figure: E4 learning-gain, multidim vs scalar, per config.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = e4_df["config"].tolist()
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.bar(x - w / 2, e4_df["E4_multidim_lg"], w, label="Six-component", color="#2c6fbb")
    ax.bar(x + w / 2, e4_df["E4_scalar_lg"], w, label="Scalar (learning-gain only)", color="#d98c3f")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean cumulative learning gain (held-out)")
    ax.set_title("E4 - six-component vs scalar reward, by saturation-remedy config")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig_path = sp.PATHS["figures"] / "r3_online_e4_separation.png"
    fig.savefig(fig_path, dpi=200)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
