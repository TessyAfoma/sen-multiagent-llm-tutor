#!/usr/bin/env python3
"""pooled_calibrated.py - pooled (post hoc) summary over seeds x reply sets for the calibrated learner.

Why this script exists
----------------------
Single runs of the corrected E2/E4 are underpowered and move with the language-model reply
sample, so the manuscript reports, per configuration: how many runs point in the positive
direction, how many are significant on their own, and one pooled paired test in which each
learner's outcome is first averaged over all runs (5 seeds x 2 reply sets = 10 runs). The
pooled test was specified after the per-run results were seen and is reported as post hoc.
Every number quoted in the manuscript's Table 8 and Section 3.5 is produced here, so the
text never relies on hand transcription.

Output: ``outputs/calibrated/TABLE8_pooled.csv`` (printed as well).
"""
from __future__ import annotations

import glob
import os
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
import run_r4_online as r4  # noqa: E402  (paired_report: Wilcoxon, matched rank-biserial, bootstrap CI)

CONFIGS = [("e0.0_r2", "As-registered (no exploration)"),
           ("e0.0_r20_intent", "Intent in state, no exploration"),
           ("e0.2_r20", "Exploration only"),
           ("e0.2_r20_intent", "Exploration + intent")]


def files_for(cfg: str, kind: str, learner: str = "calibrated") -> list[str]:
    """Return the per-seed CSVs of one configuration across reply sets 1 and 2.

    Parameters
    ----------
    cfg : str
        Configuration tag fragment, e.g. ``e0.2_r20_intent``.
    kind : str
        ``per_learner`` or ``results`` or ``diagnostics``.
    learner : str
        Learner dynamics tag.

    Returns
    -------
    list[str]
        Matching single-seed files (label draw 0 only).
    """
    pat = re.compile(rf"{kind}_corrected_{learner}_s\d+_{re.escape(cfg)}_d0(_rep2)?\.csv$")
    return sorted(f for f in glob.glob(f"outputs/calibrated/{kind}_corrected_{learner}_s*.csv") if pat.search(f))


def main() -> None:
    """Build the pooled table for every configuration and both comparisons."""
    rows = []
    for cfg, label in CONFIGS:
        pl = pd.concat([pd.read_csv(f) for f in files_for(cfg, "per_learner")])
        res = pd.concat([pd.read_csv(f) for f in files_for(cfg, "results")])
        dg = pd.concat([pd.read_csv(f) for f in files_for(cfg, "diagnostics")])
        m = pl.groupby(["condition", "learner_id", "learner_type"])[["reward", "learning_gain"]].mean().reset_index()
        cond = lambda c: m[m.condition == c].sort_values("learner_id").reset_index(drop=True)  # noqa: E731
        for exp, a, b, met in [("E2: RL vs heuristic (reward)", "rl_multidim", "heuristic", "reward"),
                               ("E4: six-component vs scalar (learning gain)", "rl_multidim", "rl_scalar", "learning_gain")]:
            pooled = [x for x in r4.paired_report(cond(a), cond(b), met, "A", "B") if x["group"] == "ALL"][0]
            rr = res[(res.group == "ALL") & (res.experiment == ("E2_reward" if met == "reward" else "E4_learning_gain"))]
            rows.append({"setup": label, "comparison": exp, "runs": len(rr),
                         "positive_runs": int((rr.r > 0).sum()), "sig_runs": int(rr.sig.sum()),
                         "pooled_delta": pooled["delta"], "baseline_mean": pooled["B"],
                         "rel_pct": round(100 * pooled["delta"] / pooled["B"], 2),
                         "r": pooled["r"], "ci95": pooled["ci95"], "p": pooled["p"],
                         "pairs_tried_min": dg["multidim_pairs_tried_share"].min(),
                         "pairs_tried_max": dg["multidim_pairs_tried_share"].max(),
                         "E4_differ": "; ".join(dg["E4_policies_differ_states"].astype(str))})
    t = pd.DataFrame(rows)
    t.to_csv("outputs/calibrated/TABLE8_pooled.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 20, "display.max_colwidth", 60):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
