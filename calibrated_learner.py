"""Real-data-calibrated simulated learner for the SEN multi-agent tutor.

Why this module exists
----------------------
The hand-specified learner model has no empirical anchor: its additive +0.30-per-good-response rule drives confidence to the ceiling in
~3 episodes, producing the 87% zero-gain saturation that undermines the E3/E4 outcome.
This module replaces that rule with one calibrated to the ASSISTments 2012-2013 dataset
via Bayesian Knowledge Tracing (BKT), so the E2/E4 experiments can be re-run against a
learner whose *dynamics* are grounded in real learner data rather than assumption.

Parameters
----------
* Learn-rate per effective opportunity  T  = 0.182, the only fitted value: median across
  the 15 highest-volume skills (IQR 0.132-0.207) of a BKT fit to ASSISTments 2012-2013
  with each student's attempts in time order and slip/guess bounded at 0.10/0.30
  (``fit_bkt_assistments.py``). An earlier fit took attempts in file order, which is not
  chronological, and gave 0.052; that value is superseded.
* Plateau 0.85, update noise SD 0.015 and ineffective decay 0.02 are design choices, not
  fitted values (BKT slip/guess are observation noise, not state noise).
* Behaviour under sustained best-case teaching is reported by
  ``check_calibrated_learner.py``.

Design
------
``CalibratedSimulatedLearner`` subclasses ``sen_pipeline.SimulatedLearner`` and overrides
only ``process_response``. It keeps the SEN-specific parts of the original design intact
(the per-learner initial confidence and the cognitive-load / scaffolding gates that define
what "effective teaching" means for each SEN profile); it changes only *how a gated,
effective interaction moves the learner* — from a fixed additive jump to a BKT-style
multiplicative approach toward the plateau with diminishing returns. ``make_calibrated_factory``
returns the one-argument ``profile -> learner`` factory the E2/E4 harness injects, exactly
as ``r3_saturation.make_learner_factory`` does, so the calibrated learner is a drop-in.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from sen_pipeline import (
    SimulatedLearner,
    LearningState,
    KnowledgeLevel,
    AgentResponse,
    assess_cognitive_load_for_learner,
    assess_scaffolding_for_learner,
    _KNOWLEDGE_LEVEL_ORDINAL,
)


@dataclass(frozen=True)
class CalibConfig:
    """Calibrated learner-dynamics parameters (learning rate fitted; others design choices).

    Attributes
    ----------
    learn_rate : float, default 0.182
        BKT learning rate (fitted, time-ordered; see module docstring), used as the
        fraction of remaining distance moved per fully-effective opportunity. A gated,
        fully-effective response moves confidence a fraction ``learn_rate`` of the
        remaining distance to ``plateau`` (diminishing returns), so no single
        response can saturate the learner.
    plateau : float, default 0.85
        Attainable performance ceiling. Real learners plateau well below 1.0; this
        replaces the submitted model's hard 1.0 ceiling and removes the zero-variance
        saturation floor.
    noise_sigma : float, default 0.015
        SD of symmetric Gaussian noise on the state update (design choice).
    ineffective_decay : float, default 0.02
        Fraction of current confidence shed when a response meets neither gate
        (mild disengagement / forgetting under poor teaching).
    label : str, default "calibrated"
        Short tag for figures and result tables.
    """

    learn_rate: float = 0.182
    plateau: float = 0.85
    noise_sigma: float = 0.015
    ineffective_decay: float = 0.02
    label: str = "calibrated"


# Canonical configuration used in the paper.
CALIBRATED = CalibConfig()


class CalibratedSimulatedLearner(SimulatedLearner):
    """Simulated learner whose confidence dynamics are calibrated to real ITS data.

    Identical to ``sen_pipeline.SimulatedLearner`` except for ``process_response``:
    the cognitive-load and scaffolding gates (SEN-profile-specific) still decide how
    *effective* a response is, but an effective interaction now applies a BKT-style
    multiplicative approach toward ``config.plateau`` at rate ``config.learn_rate``
    rather than a fixed additive increment.
    """

    def __init__(
        self,
        learner_profile,
        initial_confidence: float = 0.30,
        initial_knowledge_level: KnowledgeLevel = KnowledgeLevel.BASIC,
        config: CalibConfig = CALIBRATED,
    ) -> None:
        """Initialise a calibrated learner.

        Parameters
        ----------
        learner_profile : LearnerProfile
            The SEN profile this learner represents (unchanged from the base class).
        initial_confidence : float, default 0.30
            Starting confidence; the SEN population sampler still supplies this per
            learner. Calibration anchors the *dynamics*, not the SEN-specific start.
        initial_knowledge_level : KnowledgeLevel, default BASIC
            Starting knowledge level.
        config : CalibConfig, default CALIBRATED
            The fitted dynamics parameters.
        """
        super().__init__(learner_profile, initial_confidence, initial_knowledge_level)
        self.config = config

    def process_response(
        self, response: AgentResponse, difficulty: Optional[float] = None
    ) -> tuple[LearningState, LearningState]:
        """Update confidence by a BKT-style approach to the plateau; return (pre, post).

        The two gates give a teaching-quality fraction ``q in {0, 0.5, 1}`` (half for
        each of the cognitive-load and scaffolding checks passed). An effective
        interaction raises confidence by ``learn_rate * q * (plateau - confidence)``
        (diminishing returns, no saturation in a few steps); a fully ineffective one
        sheds ``ineffective_decay * confidence``. Symmetric Gaussian noise is added and
        confidence is clipped to ``[0, plateau]``. The RNG is consumed in the same order
        as the base class (one ``gauss`` for noise, then one conditional ``random`` for
        the knowledge-level advance).

        Parameters
        ----------
        response : AgentResponse
            The response the learner reacts to (only ``.text`` is read).
        difficulty : float, optional
            Accepted for interface compatibility with the harness; unused here because
            difficulty enters through the calibrated rate/plateau, not a separate term.

        Returns
        -------
        tuple[LearningState, LearningState]
            ``(pre_state, post_state)``; ``self.current_state`` is set to ``post_state``.
        """
        pre_state = self.current_state
        conf = pre_state.confidence

        clt_result = assess_cognitive_load_for_learner(response.text, self.learner_profile)
        scaffolding_result = assess_scaffolding_for_learner(response.text, self.learner_profile)

        # Teaching-quality fraction in {0, 0.5, 1}: half credit per gate passed.
        q = 0.5 * (0.0 if clt_result.exceeds_threshold else 1.0) \
            + 0.5 * (1.0 if scaffolding_result.meets_requirement else 0.0)

        # BKT-style multiplicative approach toward the plateau (diminishing returns).
        gain = self.config.learn_rate * q * (self.config.plateau - conf)
        if q == 0.0:
            gain -= self.config.ineffective_decay * conf

        # Outcome noise - FIRST RNG call, matching the base class's single gauss draw.
        noise = random.gauss(mu=0.0, sigma=self.config.noise_sigma)

        new_confidence = max(0.0, min(self.config.plateau, conf + gain + noise))

        # Knowledge-level advance - SECOND (conditional) RNG call, same rule/order as base.
        new_knowledge_level = pre_state.knowledge_level
        if new_confidence >= 0.75 and random.random() < 0.25:
            current_ordinal = _KNOWLEDGE_LEVEL_ORDINAL[pre_state.knowledge_level]
            if current_ordinal < 2:
                ordinal_to_level = {v: k for k, v in _KNOWLEDGE_LEVEL_ORDINAL.items()}
                new_knowledge_level = ordinal_to_level[current_ordinal + 1]

        post_state = LearningState(
            confidence=round(new_confidence, 4), knowledge_level=new_knowledge_level
        )
        self.current_state = post_state
        return pre_state, post_state


def make_calibrated_factory(config: CalibConfig = CALIBRATED):
    """Return a one-argument factory ``profile -> CalibratedSimulatedLearner``.

    Mirrors ``r3_saturation.make_learner_factory``: the E2/E4 harness builds learners
    as ``SimulatedLearner(profile)``, and swapping in this factory is the single
    injection point needed to re-run those experiments under the calibrated learner.

    Parameters
    ----------
    config : CalibConfig, default CALIBRATED
        The calibrated dynamics every produced learner carries.

    Returns
    -------
    callable
        A function taking a ``LearnerProfile`` and returning a configured
        ``CalibratedSimulatedLearner``.
    """

    def factory(profile) -> CalibratedSimulatedLearner:
        """Build one calibrated learner for ``profile``."""
        return CalibratedSimulatedLearner(profile, config=config)

    return factory
