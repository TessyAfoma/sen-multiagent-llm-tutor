#!/usr/bin/env python3
"""fit_bkt_assistments.py - fit Bayesian Knowledge Tracing to ASSISTments 2012-2013 (manuscript §2.6.2).

Why this script exists
----------------------
The calibrated learner (``calibrated_learner.py``) takes its learning rate (0.182 per
opportunity) from a BKT fit to real tutoring logs. This script is that fit, so the number in
the manuscript can be reproduced from the public dataset.

Data
----
ASSISTments 2012-2013 skill-builder data with affect predictions
(``2012-2013-data-with-predictions-4-final.csv``, ~2.9 GB), available from the ASSISTments
data pages (Heffernan and Heffernan, 2014). It is not redistributed in this repository;
download it and pass its path with ``--csv``.

Sample (matches the manuscript)
-------------------------------
* The first 1,000,000 rows of the file (a bounded sample; the file is ordered by student).
* Rows with a skill label and binary correctness (``correct`` in {0, 1}).
* One sequence per (student, skill), ordered by ``start_time`` (chronological practice order).
* Sequences of at least two attempts (a single attempt carries no information on learning).
This yields 91,183 sequences across 186 skills.

Model
-----
Standard four-parameter BKT (Corbett and Anderson, 1995): initial mastery L0, learning rate T,
slip S and guess G, fitted by maximum likelihood with the forward recursion. Slip and guess are
bounded at 0.10 and 0.30 to prevent degenerate solutions (Baker, Corbett and Aleven, 2008).
Fits are made pooled over all skills and separately for the 15 skills with most observations;
the manuscript reports the median and interquartile range across those 15 skills.

Usage
-----
    python fit_bkt_assistments.py --csv /path/to/2012-2013-data-with-predictions-4-final.csv

Output: ``outputs/calibration/bkt_fit.csv`` (one row per fit) and a printed summary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

N_ROWS = 1_000_000
TOP_K = 15
BOUNDS = [(1e-3, 0.999), (1e-3, 0.999), (1e-3, 0.10), (1e-3, 0.30)]   # L0, T, S, G
STARTS = [(0.5, 0.1, 0.05, 0.2), (0.3, 0.05, 0.08, 0.25), (0.7, 0.2, 0.02, 0.1)]


def load_sequences(csv: str) -> pd.DataFrame:
    """Load the bounded sample and return chronologically ordered (student, skill) attempts.

    Parameters
    ----------
    csv : str
        Path to the ASSISTments 2012-2013 CSV.

    Returns
    -------
    pandas.DataFrame
        Columns ``user_id, skill, start_time, correct``, restricted to sequences of at least
        two attempts and sorted by student, skill and time.
    """
    d = pd.read_csv(csv, nrows=N_ROWS, usecols=["user_id", "skill", "start_time", "correct"],
                    low_memory=False)
    d = d[d["correct"].isin([0, 1])].dropna(subset=["skill"])
    d["start_time"] = pd.to_datetime(d["start_time"], format="ISO8601")
    d = d.sort_values(["user_id", "skill", "start_time"], kind="stable")
    n = d.groupby(["user_id", "skill"])["correct"].transform("size")
    return d[n >= 2].reset_index(drop=True)


def to_padded(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Convert attempts into a length-sorted padded matrix for vectorised likelihoods.

    Parameters
    ----------
    df : pandas.DataFrame
        Attempts for one fit (already sorted within sequence).

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``obs`` (n_seq x max_len, 0/1, padded with 0) with sequences sorted longest first, and
        ``active`` (max_len,) giving how many sequences are still running at each step.
    """
    seqs = [g.to_numpy(dtype=np.int8) for _, g in df.groupby(["user_id", "skill"], sort=False)["correct"]]
    seqs.sort(key=len, reverse=True)
    lens = np.array([len(s) for s in seqs])
    obs = np.zeros((len(seqs), lens[0]), dtype=np.int8)
    for i, s in enumerate(seqs):
        obs[i, :len(s)] = s
    active = np.array([(lens > t).sum() for t in range(lens[0])])
    return obs, active


def neg_log_lik(p: np.ndarray, obs: np.ndarray, active: np.ndarray) -> float:
    """Negative log-likelihood of BKT parameters via the forward recursion.

    Parameters
    ----------
    p : numpy.ndarray
        (L0, T, S, G).
    obs : numpy.ndarray
        Padded 0/1 observations, longest sequences first.
    active : numpy.ndarray
        Number of live sequences at each step.

    Returns
    -------
    float
        Negative log-likelihood summed over all observed attempts.
    """
    l0, t, s, g = p
    pk = np.full(obs.shape[0], l0)
    ll = 0.0
    for step, n in enumerate(active):
        pk = pk[:n]
        y = obs[:n, step]
        p_correct = pk * (1 - s) + (1 - pk) * g
        p_obs = np.where(y == 1, p_correct, 1 - p_correct)
        ll += np.log(np.clip(p_obs, 1e-12, None)).sum()
        post = np.where(y == 1, pk * (1 - s) / p_correct, pk * s / (1 - p_correct))
        pk = post + (1 - post) * t
    return -ll


def fit(df: pd.DataFrame) -> dict:
    """Fit BKT by bounded maximum likelihood, keeping the best of several starting points.

    Parameters
    ----------
    df : pandas.DataFrame
        Attempts for one fit.

    Returns
    -------
    dict
        Fitted L0, T, S, G, the negative log-likelihood, and the numbers of sequences and attempts.
    """
    obs, active = to_padded(df)
    best = min((minimize(neg_log_lik, x0, args=(obs, active), method="L-BFGS-B", bounds=BOUNDS)
                for x0 in STARTS), key=lambda r: r.fun)
    l0, t, s, g = best.x
    return {"L0": l0, "T": t, "S": s, "G": g, "nll": best.fun,
            "n_sequences": obs.shape[0], "n_attempts": int(active.sum())}


def main() -> None:
    """Fit the pooled and per-skill models and save/print the summary."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()

    df = load_sequences(args.csv)
    print(f"Sample: {df.groupby(['user_id', 'skill']).ngroups:,} sequences, "
          f"{df['skill'].nunique()} skills, {len(df):,} attempts")
    rows = [{"fit": "pooled", **fit(df)}]
    for sk in df["skill"].value_counts().index[:TOP_K]:
        rows.append({"fit": sk, **fit(df[df["skill"] == sk])})
    res = pd.DataFrame(rows)
    out = Path(__file__).resolve().parent / "outputs" / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "bkt_fit.csv", index=False)

    top = res.iloc[1:]
    q = lambda c: np.percentile(top[c], [25, 50, 75])  # noqa: E731
    print(res.round(3).to_string(index=False))
    for c in ["L0", "T", "S", "G"]:
        lo, md, hi = q(c)
        print(f"Top-{TOP_K} skills {c}: median {md:.3f} [IQR {lo:.3f}, {hi:.3f}] | pooled {res.loc[0, c]:.3f}")
    l0, t = np.median(top["L0"]), np.median(top["T"])
    n90 = np.log(0.10 / (1 - l0)) / np.log(1 - t)
    print(f"Opportunities to P(mastery) = 0.90 from median L0 at median T: {n90:.1f}")


if __name__ == "__main__":
    main()
