#!/usr/bin/env python3
"""plot_e1_population.py - manuscript Figure 3: E1 SEN-compliance, specialist vs generalist agents.

Why this script exists
----------------------
Figure 3 shows mean SEN-compliance per SEN type for the specialist and generalist-only
systems across the 90-learner population (the values in Table 5). This script draws it from
the saved per-learner evaluation checkpoints, so the figure can be regenerated without any
language-model calls.

Inputs:  outputs/checkpoints/r4_e1_specialist_pop30.pkl, r4_e1_generic_pop30.pkl
Output:  figures/fig_E1_population.png (or ``--out``)

Usage
-----
    python plot_e1_population.py
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CK = HERE / "outputs" / "checkpoints"
TYPES = [("asd", "ASD"), ("dyslexia", "DYSLEXIA"), ("adhd", "ADHD")]


def type_means(name: str) -> dict:
    """Mean SEN-compliance per SEN type from one E1 evaluation checkpoint.

    Parameters
    ----------
    name : str
        Checkpoint name without extension.

    Returns
    -------
    dict
        learner_type -> mean SEN-compliance across that type's 30 learners.
    """
    with open(CK / f"{name}.pkl", "rb") as f:
        df = pickle.load(f)["per_learner"]
    return df.groupby("learner_type")["sen_compliance"].mean().to_dict()


def main() -> None:
    """Draw and save the grouped bar chart."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE / "figures" / "fig_E1_population.png"))
    args = ap.parse_args()
    spec, gen = type_means("r4_e1_specialist_pop30"), type_means("r4_e1_generic_pop30")
    x = np.arange(len(TYPES)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    bs = ax.bar(x - w / 2, [spec[t] for t, _ in TYPES], w, label="Specialist agents", color="#2f6fae")
    bg = ax.bar(x + w / 2, [gen[t] for t, _ in TYPES], w, label="Generalist agents only", color="#e08b2c")
    for bars in (bs, bg):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in TYPES])
    ax.set_ylim(0, 1); ax.set_ylabel("Mean SEN-compliance (0–1)")
    ax.set_title("E1 — SEN-compliance: specialist vs generalist agents (population, n = 30/type)")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(args.out, dpi=150)
    print("Saved:", args.out, {t: (round(spec[t], 3), round(gen[t], 3)) for t, _ in TYPES})


if __name__ == "__main__":
    main()
