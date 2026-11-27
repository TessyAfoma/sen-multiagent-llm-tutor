#!/usr/bin/env python3
"""check_calibrated_learner.py - behavioural checks of the calibrated learner's update rule.

Why this script exists
----------------------
§2.6.2 reports how the calibrated learner behaves under sustained teaching (trajectory,
zero-gain rate, ceiling share, best- versus worst-case gain). This script produces those
numbers directly from the update rule in ``calibrated_learner.py``, so they are reproducible
and can be compared across learning rates.

Procedure
---------
For each learning rate, 2,000 simulated learners start at confidence 0.30 and receive 30
episodes of uniform teaching quality q (1 = both gates passed, 0 = neither). Each episode
applies exactly the rule in ``CalibratedSimulatedLearner.process_response``:
``gain = rate*q*(plateau - c)``, minus ``decay*c`` when q = 0, plus N(0, sigma) noise,
clipped to [0, plateau]. Reported: mean confidence at episodes 1/5/10/20/30; share of
episodes with zero or negative gain; share of episodes ending within 0.01 of the plateau;
mean per-episode gain for q = 1 and q = 0; and the first episode at which mean confidence
exceeds 0.75 (the threshold at which knowledge level can advance).

Usage
-----
    python check_calibrated_learner.py --rates 0.052 0.182
"""
from __future__ import annotations

import argparse

import numpy as np

from calibrated_learner import CALIBRATED


def simulate(rate: float, q: float, n: int = 2000, episodes: int = 30, seed: int = 42) -> np.ndarray:
    """Simulate confidence trajectories under constant teaching quality.

    Parameters
    ----------
    rate : float
        Learning rate per fully effective episode.
    q : float
        Teaching-quality fraction (0, 0.5 or 1).
    n : int
        Number of simulated learners.
    episodes : int
        Episodes per learner.
    seed : int
        RNG seed.

    Returns
    -------
    numpy.ndarray
        Confidence array of shape (n, episodes + 1), column 0 being the start (0.30).
    """
    cfg = CALIBRATED
    rng = np.random.default_rng(seed)
    c = np.full(n, 0.30)
    out = [c.copy()]
    for _ in range(episodes):
        gain = rate * q * (cfg.plateau - c)
        if q == 0:
            gain = gain - cfg.ineffective_decay * c
        c = np.clip(c + gain + rng.normal(0, cfg.noise_sigma, n), 0, cfg.plateau)
        out.append(c.copy())
    return np.array(out).T


def main() -> None:
    """Print the behavioural summary for each requested learning rate."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rates", nargs="+", type=float, default=[CALIBRATED.learn_rate])
    args = ap.parse_args()
    for rate in args.rates:
        best, worst = simulate(rate, 1.0), simulate(rate, 0.0)
        gb, gw = np.diff(best, axis=1), np.diff(worst, axis=1)
        m = best.mean(axis=0)
        cross = next((e for e in range(1, len(m)) if m[e] > 0.75), None)
        print(f"rate {rate:.3f}: mean confidence ep1/5/10/20/30 = "
              + " / ".join(f"{m[e]:.2f}" for e in (1, 5, 10, 20, 30))
              + f" | zero-or-negative gain {np.mean(gb <= 0):.0%}"
              + f" | within 0.01 of plateau {np.mean(best[:, 1:] >= CALIBRATED.plateau - 0.01):.0%}"
              + f" | mean gain best {gb.mean():.4f} vs worst {gw.mean():.4f}"
              + f" | mean conf > 0.75 from episode {cross}")
        for lo, hi in ((1, 10), (11, 20), (21, 30)):
            seg = gb[:, lo - 1:hi]
            print(f"     episodes {lo:2d}-{hi:2d}: zero-or-negative gain {np.mean(seg <= 0):.0%}, mean gain {seg.mean():.4f}")


if __name__ == "__main__":
    main()
