#!/usr/bin/env python3
"""summarise_calibrated.py - one table across all Step-3 runs (pooled 90-learner rows).

Why this script exists
----------------------
Step 3 produces one results/diagnostics CSV per configuration (learner x exploration x
intent x label draw), each over several seeds. This collapses them into a single
seed-aggregated comparison so the write-up quotes numbers from one audited table.

For each configuration and experiment (E2 reward: RL vs heuristic; E4 learning gain:
six-component vs scalar) it reports, over seeds: how many seeds were significant at
p < .05 (uncorrected, per seed, as in the paper), the range and median of the matched-pairs
rank-biserial r, and the mean raw difference. Diagnostics add mean state-agent coverage and
the share of evaluation decisions taken by the learned policy.

Output: ``outputs/calibrated/SUMMARY_step3.csv`` (also printed).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs" / "calibrated"


def parse_tag(name: str) -> dict:
    """Recover the configuration from a corrected-run file name.

    Parameters
    ----------
    name : str
        File stem, e.g. ``results_corrected_calibrated_s42-43_e0.2_r20_intent_d0``.

    Returns
    -------
    dict
        learner, epsilon, rounds, intent, label_draw (empty dict if the name does not match).
    """
    m = re.match(r"results_corrected_(\w+?)_s[\d-]+_e([\d.]+)_r(\d+)(_intent)?_d(\d+)(?:_rep(\d+))?$", name)
    if not m:
        return {}
    return {"learner": m.group(1), "epsilon": float(m.group(2)), "rounds": int(m.group(3)),
            "intent": bool(m.group(4)), "label_draw": int(m.group(5)),
            "reply_set": int(m.group(6) or 1)}


def main() -> None:
    """Pool every corrected-run file (any seed split) by configuration and save the summary."""
    res_all, dg_all = [], []
    for f in sorted(OUT.glob("results_corrected_*.csv")):
        cfg = parse_tag(f.stem)
        if not cfg:
            continue
        res_all.append(pd.read_csv(f).assign(**cfg))
        dg_all.append(pd.read_csv(f.with_name(f.name.replace("results_", "diagnostics_"))).assign(**cfg))
    keys = ["learner", "epsilon", "rounds", "intent", "label_draw", "reply_set"]
    res = pd.concat(res_all).drop_duplicates(keys + ["experiment", "group", "seed"])
    dg = pd.concat(dg_all).drop_duplicates(keys + ["seed"])
    rows = []
    for key, g in res[res["group"] == "ALL"].groupby(keys + ["experiment"]):
        cfg, exp = tuple(key[:-1]), key[-1]
        d = dg.set_index(keys).loc[[cfg]]
        rows.append({**dict(zip(keys, cfg)), "experiment": exp, "seeds": " ".join(map(str, sorted(g["seed"]))),
                     "seeds_sig": f"{int(g['sig'].sum())}/{len(g)}",
                     "r_min": g["r"].min(), "r_median": g["r"].median(), "r_max": g["r"].max(),
                     "mean_delta": round(g["delta"].mean(), 5),
                     "pairs_tried": round(d["multidim_pairs_tried_share"].mean(), 3),
                     "eval_policy_share": round(d["eval_rl_share_multidim"].mean(), 3),
                     "E4_policies_differ": "; ".join(d["E4_policies_differ_states"].astype(str))})
    s = pd.DataFrame(rows).sort_values(["experiment", "learner", "reply_set", "label_draw", "epsilon", "intent"])
    s.to_csv(OUT / "SUMMARY_step3.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
