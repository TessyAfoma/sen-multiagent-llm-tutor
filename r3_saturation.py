"""r3_saturation.py - R3 saturation-mitigation remedies for the SEN multi-agent tutor.

Purpose
-------
Addresses the supervisor's Q4 / experimental-limits comment on the revision: the
confidence-*saturation* problem that Notebook 6 (manipulation check) diagnosed was
never actually *fixed*, so E3 (reward-component sweep) and E4 (reward grounding)
ran on a learning-gain outcome that is zero for ~80% of episodes. With no outcome
variance, those experiments could not detect a reward-design effect even if one
existed.

Notebook 6 *named* three remedies as future work but implemented none of them:

    (i)   reset the learner's confidence between sessions,
    (ii)  cap the per-episode confidence gain, and
    (iii) pose harder queries so confidence does not hit the 1.0 ceiling.

This module implements all three as independently switchable knobs on a drop-in
subclass of the pipeline's ``SimulatedLearner`` (``R3SimulatedLearner``), so that:

  * with every remedy OFF the learner reproduces the submitted baseline
    *bit-for-bit* - it consumes the RNG stream in exactly the same order as
    ``sen_pipeline.SimulatedLearner`` - which keeps the frozen baseline a valid
    comparison point and gives us a hard sanity check (see
    ``assert_reproduces_baseline``); and
  * each remedy can be switched on alone or in combination, via an ``R3Config``,
    and fed straight into the existing E3/E4 harness (which constructs learners
    through a factory, so only the factory needs swapping).

Nothing in this module calls an LLM. The learner dynamics are offline and
deterministic given a seed, which is what lets Notebook 7 verify that outcome
variance is restored *before* any OpenRouter quota is spent on the online E3/E4
re-runs.

Recommended single fix
----------------------
Per the revision plan, remedy (iii) - the difficulty-scaled update - is the
recommended single fix. It attacks the root cause (a too-easy task that lets
confidence climb monotonically to the 1.0 ceiling by episode ~3) rather than
masking the symptom, and it supplies the *difficulty scaling* the learner model
was found to lack in the handoff's learner-model audit: harder queries yield
smaller confidence gains, can cause a confidence *drop* when the response misses
a gate, and are governed by a difficulty-dependent attainment ceiling so a single
good explanation never makes a learner fully confident on hard material.

This module is scoped to *saturation* only (Q4). It deliberately does not touch
the known reward-component collinearity / causal-decoupling issue (handoff section 5);
that is a separate, honestly-reported limitation and may mean the six-component
reward still does not separate from the scalar even once variance is restored.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from sen_pipeline import (
    SimulatedLearner,
    LearningState,
    KnowledgeLevel,
    AgentResponse,
    TutoringStrategy,
    assess_cognitive_load_for_learner,
    assess_scaffolding_for_learner,
    estimate_learning_gain,
    _KNOWLEDGE_LEVEL_ORDINAL,
    _SIMULATED_QUERY_BANK as _BASELINE_QUERY_BANK,
)

# --------------------------------------------------------------------------- #
# Difficulty-tiered query bank (remedy iii).                                   #
#                                                                             #
# The baseline bank (sen_pipeline._SIMULATED_QUERY_BANK) is treated as the    #
# EASY tier (difficulty 0.0); it is reused verbatim so the baseline path can  #
# draw from the identical object. The MEDIUM (0.5) and HARD (1.0) tiers add   #
# queries whose content genuinely demands denser, higher-load explanations -  #
# the kind that, in the online runs, make the cognitive-load / scaffolding    #
# gates harder to satisfy, and that here carry the difficulty signal the      #
# learner update consumes.                                                     #
# --------------------------------------------------------------------------- #

_MEDIUM_QUERIES: tuple[tuple[str, str], ...] = (
    ("conceptual", "How does variable scope work when a function is defined inside another function?"),
    ("conceptual", "What is the difference between passing by value and passing by reference?"),
    ("procedural", "How do I write a function that returns another function?"),
    ("procedural", "How do I iterate over a dictionary's keys and values at the same time?"),
    ("feedback_request", "I wrote a recursive factorial but it never stops - what am I missing?"),
    ("conceptual", "Why does modifying a list inside a loop over that same list behave unexpectedly?"),
)

_HARD_QUERIES: tuple[tuple[str, str], ...] = (
    ("conceptual", "Why does a mutable default argument persist its state across separate calls to the function?"),
    ("conceptual", "How do Python closures capture loop variables, and why do late-binding bugs happen?"),
    ("procedural", "How would I implement a decorator that caches results while preserving the wrapped function's signature?"),
    ("conceptual", "What is the difference between shallow and deep copying for nested mutable structures, and when does it bite?"),
    ("feedback_request", "My generator-based pipeline gives wrong totals when I reuse the generator - is my mental model wrong?"),
    ("conceptual", "Why can two variables that look equal behave differently under identity versus equality comparison?"),
)

#: Difficulty value attached to each tier. Confidence saturation is a function
#: of this scalar, not of the text, so the offline checks can drive dynamics
#: deterministically while the online runs also benefit from the harder text.
_EASY_D, _MEDIUM_D, _HARD_D = 0.0, 0.5, 1.0

#: Tiered bank as (query_type, text, difficulty) triples.
_R3_QUERY_BANK: tuple[tuple[str, str, float], ...] = tuple(
    [(qt, tx, _EASY_D) for (qt, tx) in _BASELINE_QUERY_BANK]
    + [(qt, tx, _MEDIUM_D) for (qt, tx) in _MEDIUM_QUERIES]
    + [(qt, tx, _HARD_D) for (qt, tx) in _HARD_QUERIES]
)

#: The three distinct difficulty levels, in ascending order, used for weighted
#: tier sampling.
_TIER_DIFFICULTIES: tuple[float, float, float] = (_EASY_D, _MEDIUM_D, _HARD_D)


@dataclass
class R3Config:
    """Switches for the three R3 saturation remedies.

    Every field defaults to the remedy being OFF; the all-default config makes
    :class:`R3SimulatedLearner` behave identically to the pipeline baseline
    (verified by :func:`assert_reproduces_baseline`).

    Attributes
    ----------
    reset_per_session : int or None, default None
        Remedy (i). If set, the learner's confidence (and knowledge level) is
        reset to its initial value at the start of every ``reset_per_session``
        episodes. ``None`` disables resetting (the baseline: one persistent
        learner for the whole run).
    gain_cap : float or None, default None
        Remedy (ii). If set, the per-episode confidence delta is clamped so it
        can never exceed ``gain_cap`` (the positive side only; losses are left
        unclamped). ``None`` disables the cap. Slows the climb so dynamic range
        spreads over more episodes; does not by itself prevent eventual
        saturation.
    harder_queries : bool, default False
        Remedy (iii), the recommended single fix. When True the learner draws
        from the difficulty-tiered bank and applies the difficulty-scaled update
        plus a difficulty-dependent attainment ceiling (see the parameters
        below). This is the only remedy that structurally prevents the 1.0-ceiling
        pile-up.
    diff_gain_attenuation : float, default 0.85
        Remedy (iii) parameter. Positive confidence contributions are scaled by
        ``(1 - diff_gain_attenuation * difficulty)``, so a good response on a
        hard query yields a much smaller gain than on an easy one. Only used when
        ``harder_queries`` is True.
    diff_loss_amplification : float, default 0.5
        Remedy (iii) parameter. Negative confidence contributions are scaled by
        ``(1 + diff_loss_amplification * difficulty)``, so a response that misses
        a gate on a hard query costs more confidence. Only used when
        ``harder_queries`` is True.
    ceiling_slope : float, default 0.55
        Remedy (iii) parameter. On a query of difficulty ``d`` the learner's
        confidence is clipped to an attainment ceiling of
        ``1 - ceiling_slope * d``. Hard queries (d=1.0) cap confidence at
        ``1 - ceiling_slope``, so a learner is never fully confident on hard
        material and a difficulty mix keeps confidence oscillating in a band
        rather than pinned at 1.0. Only used when ``harder_queries`` is True.
    difficulty_weights : tuple of three floats, default (1.0, 1.0, 1.0)
        Remedy (iii) parameter. Relative sampling weights for the (easy, medium,
        hard) tiers in :meth:`R3SimulatedLearner.generate_query`. The default is
        a uniform mix across the three tiers. Only used when ``harder_queries``
        is True.
    label : str, default "baseline"
        Human-readable name for this configuration, used in report tables and
        figures (e.g. "baseline", "reset", "cap", "harder", "combined").
    """

    reset_per_session: Optional[int] = None
    gain_cap: Optional[float] = None
    harder_queries: bool = False
    diff_gain_attenuation: float = 0.85
    diff_loss_amplification: float = 0.5
    ceiling_slope: float = 0.55
    difficulty_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    label: str = "baseline"

    def any_remedy_active(self) -> bool:
        """Return True if at least one remedy is switched on.

        Returns
        -------
        bool
            True when any of the three remedies is active; False for the
            all-default (baseline-equivalent) configuration.
        """
        return (self.reset_per_session is not None) or (self.gain_cap is not None) or self.harder_queries


# Convenience presets for the four conditions Notebook 7 reports, plus the
# recommended combined condition. Parameter values on the "harder" presets are
# the module defaults and are re-calibrated/confirmed offline in Notebook 7.
BASELINE = R3Config(label="baseline")
RESET_ONLY = R3Config(reset_per_session=5, label="reset")
CAP_ONLY = R3Config(gain_cap=0.10, label="cap")
HARDER_ONLY = R3Config(harder_queries=True, label="harder")
COMBINED = R3Config(reset_per_session=5, gain_cap=0.10, harder_queries=True, label="combined")


class R3SimulatedLearner(SimulatedLearner):
    """A :class:`sen_pipeline.SimulatedLearner` with the three R3 remedies.

    Behaviourally identical to the base class when given the default
    :class:`R3Config` (all remedies off): it draws queries from the same bank in
    the same way and consumes the random stream in the same order, so a baseline
    run reproduces the submitted numbers exactly. Switching remedies on changes
    only the confidence-update dynamics and (for remedy iii) the query source.

    Parameters
    ----------
    learner_profile : LearnerProfile
        The SEN profile this simulated learner represents.
    config : R3Config, optional
        Which remedies to apply. Defaults to the baseline-equivalent config.
    initial_confidence : float, default 0.30
        Starting confidence; also the value remedy (i) resets to.
    initial_knowledge_level : KnowledgeLevel, default KnowledgeLevel.BASIC
        Starting knowledge level; also the value remedy (i) resets to.
    """

    def __init__(
        self,
        learner_profile,
        config: Optional[R3Config] = None,
        initial_confidence: float = 0.30,
        initial_knowledge_level: KnowledgeLevel = KnowledgeLevel.BASIC,
    ) -> None:
        super().__init__(learner_profile, initial_confidence, initial_knowledge_level)
        self.config = config if config is not None else R3Config()
        self._initial_confidence = initial_confidence
        self._initial_knowledge_level = initial_knowledge_level
        self._episode_in_session = 0
        #: Difficulty of the most recently generated query; read by
        #: process_response when no explicit difficulty is passed.
        self._current_difficulty = _EASY_D

    # -- remedy (i) helper ------------------------------------------------- #
    def reset_state(self) -> None:
        """Reset confidence and knowledge level to their initial values.

        Used by remedy (i) at session boundaries. Does not touch the RNG.
        """
        self.current_state = LearningState(
            confidence=self._initial_confidence,
            knowledge_level=self._initial_knowledge_level,
        )

    # -- query generation -------------------------------------------------- #
    def generate_query(self) -> tuple[str, str]:
        """Generate a query, applying remedy (i)'s session reset and, under
        remedy (iii), drawing from the difficulty-tiered bank.

        The return signature is kept as the base class's ``(query_type, text)``
        2-tuple so the existing E3/E4 harness is unaffected; the difficulty of
        the drawn query is stashed on ``self._current_difficulty`` for
        :meth:`process_response` to read.

        When no remedy touches query selection (``harder_queries`` False) this
        draws from the *identical* baseline bank with a single ``random.choice``
        call, matching the base class's RNG consumption exactly.

        Returns
        -------
        tuple[str, str]
            ``(intended_query_type, query_text)``.
        """
        # Remedy (i): reset at the start of a new session. Pure bookkeeping,
        # no RNG use, so it does not perturb the baseline stream.
        if self.config.reset_per_session is not None and self._episode_in_session >= self.config.reset_per_session:
            self.reset_state()
            self._episode_in_session = 0
        self._episode_in_session += 1

        if self.config.harder_queries:
            tier_index = _weighted_tier_index(self.config.difficulty_weights)
            candidates = [q for q in _R3_QUERY_BANK if q[2] == _TIER_DIFFICULTIES[tier_index]]
            query_type, text, difficulty = random.choice(candidates)
            self._current_difficulty = difficulty
            return query_type, text

        self._current_difficulty = _EASY_D
        return random.choice(_BASELINE_QUERY_BANK)

    # -- learner update ---------------------------------------------------- #
    def process_response(
        self,
        response: AgentResponse,
        difficulty: Optional[float] = None,
    ) -> tuple[LearningState, LearningState]:
        """Update confidence from a received response, applying any active
        remedies, and return the ``(pre_state, post_state)`` pair.

        With all remedies off this is identical to
        :meth:`sen_pipeline.SimulatedLearner.process_response`, including the
        order of random draws (one ``random.gauss`` for the noise, then one
        conditional ``random.random`` for the knowledge-level advance). The
        remedies change only the arithmetic between those draws and the clipping
        ceiling, never the number or order of RNG calls, so a baseline config is
        reproducible.

        Parameters
        ----------
        response : AgentResponse
            The response this learner is reacting to (only ``.text`` is read).
        difficulty : float, optional
            Difficulty of the current query, 0-1. Defaults to the difficulty of
            the last query from :meth:`generate_query`. Passing it explicitly is
            how the offline checks drive dynamics without going through
            ``generate_query``. Ignored unless ``harder_queries`` is True.

        Returns
        -------
        tuple[LearningState, LearningState]
            ``(pre_state, post_state)``; ``self.current_state`` is set to
            ``post_state`` as a side effect.
        """
        d = self._current_difficulty if difficulty is None else difficulty
        pre_state = self.current_state

        clt_result = assess_cognitive_load_for_learner(response.text, self.learner_profile)
        scaffolding_result = assess_scaffolding_for_learner(response.text, self.learner_profile)

        # Same base contributions as the pipeline.
        load_contribution = 0.15 if not clt_result.exceeds_threshold else -0.10
        scaffolding_contribution = 0.15 if scaffolding_result.meets_requirement else -0.05

        # Noise draw - FIRST RNG call, identical to the base class.
        noise = random.gauss(mu=0.0, sigma=0.08)

        if self.config.harder_queries:
            # Remedy (iii): attenuate gains and amplify losses with difficulty.
            positive = max(0.0, load_contribution) + max(0.0, scaffolding_contribution)
            negative = min(0.0, load_contribution) + min(0.0, scaffolding_contribution)
            positive *= max(0.0, 1.0 - self.config.diff_gain_attenuation * d)
            negative *= (1.0 + self.config.diff_loss_amplification * d)
            raw_delta = positive + negative + noise
        else:
            raw_delta = load_contribution + scaffolding_contribution + noise

        # Remedy (ii): cap the positive per-episode gain.
        if self.config.gain_cap is not None and raw_delta > self.config.gain_cap:
            raw_delta = self.config.gain_cap

        # Remedy (iii): difficulty-dependent attainment ceiling (<= 1.0).
        ceiling = (1.0 - self.config.ceiling_slope * d) if self.config.harder_queries else 1.0
        new_confidence = max(0.0, min(ceiling, pre_state.confidence + raw_delta))

        # Knowledge-level advance - SECOND (conditional) RNG call, identical rule
        # and short-circuit order to the base class, so RNG consumption matches.
        new_knowledge_level = pre_state.knowledge_level
        if new_confidence >= 0.75 and random.random() < 0.25:
            current_ordinal = _KNOWLEDGE_LEVEL_ORDINAL[pre_state.knowledge_level]
            if current_ordinal < 2:  # not already ADVANCED
                ordinal_to_level = {v: k for k, v in _KNOWLEDGE_LEVEL_ORDINAL.items()}
                new_knowledge_level = ordinal_to_level[current_ordinal + 1]

        post_state = LearningState(confidence=round(new_confidence, 4), knowledge_level=new_knowledge_level)
        self.current_state = post_state
        return pre_state, post_state


def _weighted_tier_index(weights: tuple[float, float, float]) -> int:
    """Pick a tier index (0=easy, 1=medium, 2=hard) by relative weight.

    Uses a single ``random.random`` draw against the normalised cumulative
    weights. Only called on the ``harder_queries`` path, so it never perturbs the
    baseline RNG stream.

    Parameters
    ----------
    weights : tuple of three floats
        Relative, non-negative sampling weights for (easy, medium, hard).

    Returns
    -------
    int
        The chosen tier index, 0-2.

    Raises
    ------
    ValueError
        If the weights are all zero or contain a negative value.
    """
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError(f"difficulty_weights must be non-negative and sum > 0, got {weights!r}.")
    total = float(sum(weights))
    r = random.random() * total
    cumulative = 0.0
    for index, w in enumerate(weights):
        cumulative += w
        if r < cumulative:
            return index
    return len(weights) - 1  # numerical fallback


def make_learner_factory(config: R3Config):
    """Return a one-argument factory ``profile -> R3SimulatedLearner`` bound to
    ``config``.

    The E3/E4 harness builds learners as ``SimulatedLearner(profile)``; swapping
    in a factory is the single injection point needed to run those experiments
    under a remedy. ``make_learner_factory(BASELINE)`` yields baseline-equivalent
    learners.

    Parameters
    ----------
    config : R3Config
        The remedy configuration every produced learner will carry.

    Returns
    -------
    callable
        A function taking a ``LearnerProfile`` and returning a configured
        :class:`R3SimulatedLearner`.
    """

    def factory(profile) -> R3SimulatedLearner:
        """Build an R3SimulatedLearner for ``profile`` under the bound config."""
        return R3SimulatedLearner(profile, config=config)

    return factory
