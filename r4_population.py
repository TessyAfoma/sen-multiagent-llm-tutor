"""r4_population.py - R4 expanded learner heterogeneity for the SEN multi-agent tutor.

Purpose
-------
Addresses the supervisor's pseudo-replication critique. The submitted study uses
exactly one `LearnerProfile` per SEN type (one ASD learner, one dyslexia learner,
one ADHD learner), so E1 (SEN-specialist vs generalist agents) and E2 (RL router
vs heuristic) have only n=3 distinct learners in the whole study and can be read
only descriptively. R4 replaces each single profile with a *population*: for each
SEN type we keep the existing literature-grounded profile as the centre and sample
N distinct learners around it, making the individual learner the inferential unit
so E1/E2 (and, if scoped in, E4) become genuinely inferential.

What this changes - and what it does not
----------------------------------------
This modifies only the simulated-learner *environment*, never the system under
test (agents, router, Q-learning meta-agent, reward function). It varies only the
two continuous profile fields that causally drive the learner dynamics and the
reward's CLT/scaffolding terms - `cognitive_load_threshold` and
`scaffolding_requirement` - plus the learner's `initial_confidence`. Categorical
fields (communication style, modality, motivation style, pacing) are held at the
type default so the heterogeneity stays interpretable. The literature-grounded
defaults remain the population *centres*, so each sampled learner is distinct but
type-faithful.

R4 is built on top of R3: every population learner is wrapped in an
`R3SimulatedLearner` carrying the full `combined` saturation-mitigation config by
default. Offline verification showed `combined` keeps ~99% of the heterogeneous
population off the saturation ceiling (vs ~31% of learners still saturating under
`harder` alone, whose high-capacity tail climbs on easy queries), so almost every
learner contributes a live outcome to the paired E1/E2 tests - which is what the
powered population analysis requires. (`harder` remains the recommended *single*
fix in the R3 saturation discussion; R4 adopts the fuller mitigation where maximal
power is the goal.) So the population is heterogeneous AND non-saturating. Sampling is deterministic
given a seed and uses its own NumPy Generator, so it never perturbs the global RNG
stream the simulation consumes.

This remains a simulated, literature-informed learner, not clinical data: the
population expresses *modelled* heterogeneity, and the spread values below are a
reasoned design choice, not an empirical measurement - a limitation reported in
the write-up and the reason the expert-rater (H1) and real-learner (H2) studies
remain necessary.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from sen_pipeline import (
    LearnerProfile, LearnerType, GLOBAL_SEED,
    create_asd_profile, create_dyslexia_profile, create_adhd_profile,
)
from r3_saturation import R3SimulatedLearner, R3Config, HARDER_ONLY, COMBINED

#: Builders for the three SEN-type centres. Called (not cached) so the population
#: always centres on the pipeline's current literature-grounded defaults.
_TYPE_BUILDERS = {
    LearnerType.ASD: create_asd_profile,
    LearnerType.DYSLEXIA: create_dyslexia_profile,
    LearnerType.ADHD: create_adhd_profile,
}


@dataclass(frozen=True)
class R4HeterogeneityConfig:
    """Parameters of the population sampling model.

    Each varied field is drawn from a normal distribution centred on the SEN
    type's literature default (for the two profile gates) or on a fixed mean (for
    initial confidence), then clipped to a plausible band. Defaults give a modest
    spread: large enough for genuine between-learner variation, small enough that
    the type centres stay distinguishable (e.g. ASD CLT 0.40 vs ADHD 0.50) and
    every learner remains type-faithful.

    Attributes
    ----------
    clt_sd : float
        Standard deviation for `cognitive_load_threshold`.
    scaffold_sd : float
        Standard deviation for `scaffolding_requirement`.
    init_conf_mean : float
        Mean starting confidence (the pipeline default is 0.30).
    init_conf_sd : float
        Standard deviation for starting confidence.
    clt_clip, scaffold_clip, init_conf_clip : tuple[float, float]
        (lower, upper) bounds each sampled value is clipped to, keeping values in
        a valid and psychologically plausible range for SEN learners.
    """

    clt_sd: float = 0.06
    scaffold_sd: float = 0.06
    init_conf_mean: float = 0.30
    init_conf_sd: float = 0.07
    clt_clip: tuple[float, float] = (0.25, 0.70)
    scaffold_clip: tuple[float, float] = (0.35, 0.80)
    init_conf_clip: tuple[float, float] = (0.15, 0.55)


@dataclass(frozen=True)
class PopulationLearner:
    """One sampled member of the learner population.

    Attributes
    ----------
    learner_id : int
        Stable 1-based identifier, unique across the whole population.
    learner_type : LearnerType
        The SEN type this learner belongs to.
    profile : LearnerProfile
        The sampled, frozen profile (type centre with varied gate fields).
    initial_confidence : float
        This learner's sampled starting confidence.
    """

    learner_id: int
    learner_type: LearnerType
    profile: LearnerProfile
    initial_confidence: float


def sample_population(
    n_per_type: int,
    seed: int = GLOBAL_SEED,
    config: Optional[R4HeterogeneityConfig] = None,
) -> list[PopulationLearner]:
    """Sample a reproducible population of `n_per_type` learners per SEN type.

    For each SEN type, the type's literature-grounded profile is the centre;
    `cognitive_load_threshold`, `scaffolding_requirement` and `initial_confidence`
    are drawn from clipped normals around that centre. Sampling uses a dedicated
    NumPy Generator seeded by `seed`, so results are reproducible and independent
    of the global RNG the simulation uses.

    Parameters
    ----------
    n_per_type : int
        Number of learners to sample for each of the three SEN types.
    seed : int, default GLOBAL_SEED
        Seed for the sampling Generator.
    config : R4HeterogeneityConfig, optional
        Sampling parameters; defaults to :class:`R4HeterogeneityConfig`.

    Returns
    -------
    list[PopulationLearner]
        3 * n_per_type learners, grouped by type in the order ASD, dyslexia, ADHD.
    """
    cfg = config if config is not None else R4HeterogeneityConfig()
    rng = np.random.default_rng(seed)
    population: list[PopulationLearner] = []
    learner_id = 0
    for learner_type, builder in _TYPE_BUILDERS.items():
        base = builder()
        for _ in range(n_per_type):
            learner_id += 1
            clt = float(np.clip(rng.normal(base.cognitive_load_threshold, cfg.clt_sd), *cfg.clt_clip))
            scaffold = float(np.clip(rng.normal(base.scaffolding_requirement, cfg.scaffold_sd), *cfg.scaffold_clip))
            init_conf = float(np.clip(rng.normal(cfg.init_conf_mean, cfg.init_conf_sd), *cfg.init_conf_clip))
            profile = replace(
                base,
                cognitive_load_threshold=round(clt, 4),
                scaffolding_requirement=round(scaffold, 4),
            )
            population.append(PopulationLearner(
                learner_id=learner_id,
                learner_type=learner_type,
                profile=profile,
                initial_confidence=round(init_conf, 4),
            ))
    return population


def build_population_learner(
    pop_learner: PopulationLearner,
    r3_config: R3Config = COMBINED,
) -> R3SimulatedLearner:
    """Instantiate a simulated learner for one population member.

    Wraps the sampled profile in an :class:`R3SimulatedLearner` carrying the given
    R3 dynamics config (default: the full `combined` saturation mitigation, which
    keeps ~99% of the population off the ceiling), using the member's own sampled
    starting confidence.

    Parameters
    ----------
    pop_learner : PopulationLearner
        The sampled population member.
    r3_config : R3Config, default COMBINED
        The R3 saturation-remedy dynamics every population learner runs under.

    Returns
    -------
    R3SimulatedLearner
        A ready-to-run simulated learner for this population member.
    """
    return R3SimulatedLearner(
        pop_learner.profile,
        config=r3_config,
        initial_confidence=pop_learner.initial_confidence,
    )


def population_summary(population: list[PopulationLearner]) -> "object":
    """Return a per-type summary (count, mean, sd, min, max) of the varied fields.

    Used to verify that each type's population is faithful (centres ~ the
    literature defaults) and heterogeneous (non-trivial spread) without leaving
    the valid bands.

    Parameters
    ----------
    population : list[PopulationLearner]
        A sampled population.

    Returns
    -------
    pandas.DataFrame
        One row per (SEN type, field) with count/mean/sd/min/max.
    """
    import pandas as pd

    rows = []
    for learner_type in _TYPE_BUILDERS:
        members = [p for p in population if p.learner_type == learner_type]
        for field_label, values in (
            ("cognitive_load_threshold", [m.profile.cognitive_load_threshold for m in members]),
            ("scaffolding_requirement", [m.profile.scaffolding_requirement for m in members]),
            ("initial_confidence", [m.initial_confidence for m in members]),
        ):
            arr = np.array(values, dtype=float)
            rows.append({
                "learner_type": learner_type.value,
                "field": field_label,
                "n": len(arr),
                "mean": round(float(arr.mean()), 4),
                "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
            })
    return pd.DataFrame(rows)
