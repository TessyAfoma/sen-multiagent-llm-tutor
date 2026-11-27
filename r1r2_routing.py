"""r1r2_routing.py - R1 exploration/bandit routing baselines and R2 multi-step RL.

Addresses the supervisor's Q1 and Q2 by giving the routing comparison (E2) the
alternatives it lacked. The submitted router is a confidence-gated *greedy*,
*single-step* (gamma=0, incremental-average) policy that falls back to a heuristic
until a state-action pair has >=5 visits. E2 found it does not beat the heuristic.
Two explanations must be ruled out:

  * Q1 - maybe the null is specific to the greedy / no-exploration design. R1 adds
    four exploration policies over the SAME 27-state x 7-action space:
    epsilon-greedy, UCB1, Thompson sampling (Beta), and LinUCB (contextual).
  * Q2 - maybe it is specific to the single-step (gamma=0) formulation. R2 adds a
    temporal-difference Q-update with gamma > 0, treating a per-learner session as
    a short trajectory (the learner's knowledge/emotional state evolves across the
    session, so consecutive steps form (s, a, r, s') tuples).

Scope: this changes only the ROUTER / learning rule. The learner model is frozen
at the R4 `combined` + population environment; the agents, reward function and
state/action space are untouched. Each policy exposes the same interface so the
online runner can train and evaluate any of them uniformly against the submitted
greedy baseline, with the individual learner as the inferential unit.

All policies are tabular over `TutoringState` (hashable) except LinUCB, which uses
a 9-dim one-hot of the state (knowledge x emotional x learner). Selection takes a
NumPy Generator for reproducible exploration; evaluation uses the greedy
(exploitation) action with no update.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np

from sen_pipeline import (
    KnowledgeLevel, EmotionalState, LearnerType, TutoringStrategy, ACTION_SPACE,
)

# --- state featurisation for LinUCB (built from the enums, not hardcoded) ------
_K = list(KnowledgeLevel)
_E = list(EmotionalState)
_L = list(LearnerType)
_FEATURE_DIM = len(_K) + len(_E) + len(_L)  # 3 + 3 + 3 = 9


def state_features(state) -> np.ndarray:
    """One-hot feature vector for a TutoringState (knowledge|emotional|learner).

    Returns a length-9 float vector with exactly three 1s, one per state
    dimension. Used only by LinUCB; the tabular policies key on the state object.
    """
    x = np.zeros(_FEATURE_DIM, dtype=float)
    x[_K.index(state.knowledge_level)] = 1.0
    x[len(_K) + _E.index(state.emotional_state)] = 1.0
    x[len(_K) + len(_E) + _L.index(state.learner_type)] = 1.0
    return x


class RoutingPolicy:
    """Common interface for a routing policy.

    Subclasses implement `select` (action during training, may explore), `update`
    (learn from an observed reward; `next_state` is used only by the TD policy),
    and `greedy` (the exploitation action used at evaluation time, no update).
    """

    label: str = "policy"

    def select(self, state, rng, action_space=ACTION_SPACE):
        raise NotImplementedError

    def update(self, state, action, reward, next_state=None):
        raise NotImplementedError

    def greedy(self, state, action_space=ACTION_SPACE):
        raise NotImplementedError


class EpsilonGreedyPolicy(RoutingPolicy):
    """Epsilon-greedy over an incremental-average Q-table.

    With probability `epsilon` selects a uniform random action (exploration),
    otherwise the current greedy action. Learning is the same visit-count
    incremental average as the submitted router, so the ONLY change from the
    baseline is the exploration during training (and no heuristic fallback).

    Parameters
    ----------
    epsilon : float
        Exploration probability in [0, 1]. epsilon=0 is pure greedy.
    """

    def __init__(self, epsilon: float = 0.1):
        self.epsilon = float(epsilon)
        self.label = f"epsilon_greedy_{epsilon}"
        self._q: dict = defaultdict(float)
        self._n: dict = defaultdict(int)

    def select(self, state, rng, action_space=ACTION_SPACE):
        """Random action w.p. epsilon, else the greedy action."""
        if rng.random() < self.epsilon:
            return action_space[int(rng.integers(len(action_space)))]
        return self.greedy(state, action_space)

    def update(self, state, action, reward, next_state=None):
        """Incremental-average update: Q <- (Q*(n-1) + r) / n."""
        self._n[(state, action)] += 1
        n = self._n[(state, action)]
        q = self._q[(state, action)]
        self._q[(state, action)] = ((q * (n - 1)) + reward) / n

    def greedy(self, state, action_space=ACTION_SPACE):
        """Argmax Q over the action space (ties: first in action order)."""
        return max(action_space, key=lambda a: self._q[(state, a)])


class UCB1Policy(RoutingPolicy):
    """UCB1 over an incremental-average Q-table.

    Selects argmax [Q(s,a) + c * sqrt(ln(N_s) / n_{s,a})], trying any unvisited
    action in a state first. Exploration is deterministic given the history (the
    bonus), so `rng` is unused in selection.

    Parameters
    ----------
    c : float
        Exploration coefficient (higher = more exploration).
    """

    def __init__(self, c: float = 1.0):
        self.c = float(c)
        self.label = f"ucb1_{c}"
        self._q: dict = defaultdict(float)
        self._n: dict = defaultdict(int)

    def select(self, state, rng, action_space=ACTION_SPACE):
        """UCB1 index; unvisited actions (n=0) are selected first."""
        n_s = sum(self._n[(state, a)] for a in action_space)
        best, best_val = None, -float("inf")
        for a in action_space:
            n_sa = self._n[(state, a)]
            if n_sa == 0:
                return a
            bonus = self.c * np.sqrt(np.log(max(n_s, 1)) / n_sa)
            val = self._q[(state, a)] + bonus
            if val > best_val:
                best, best_val = a, val
        return best

    def update(self, state, action, reward, next_state=None):
        """Incremental-average update (same rule as the baseline)."""
        self._n[(state, action)] += 1
        n = self._n[(state, action)]
        q = self._q[(state, action)]
        self._q[(state, action)] = ((q * (n - 1)) + reward) / n

    def greedy(self, state, action_space=ACTION_SPACE):
        """Argmax Q (no exploration bonus at evaluation)."""
        return max(action_space, key=lambda a: self._q[(state, a)])


class ThompsonBetaPolicy(RoutingPolicy):
    """Thompson sampling with a Beta posterior per (state, action).

    Rewards lie in [0, 1], so each pair keeps a Beta(1 + sum r, 1 + sum (1-r))
    posterior (treating the reward as a success probability, the standard
    continuous-reward Thompson trick). Selection samples one draw per action and
    takes the argmax; evaluation uses the posterior mean.
    """

    def __init__(self):
        self.label = "thompson_beta"
        self._a: dict = defaultdict(lambda: 1.0)
        self._b: dict = defaultdict(lambda: 1.0)

    def select(self, state, rng, action_space=ACTION_SPACE):
        """Argmax over one Beta sample per action."""
        best, best_val = None, -float("inf")
        for a in action_space:
            draw = rng.beta(self._a[(state, a)], self._b[(state, a)])
            if draw > best_val:
                best, best_val = a, draw
        return best

    def update(self, state, action, reward, next_state=None):
        """Accumulate pseudo-successes/failures from the [0,1] reward."""
        r = min(1.0, max(0.0, float(reward)))
        self._a[(state, action)] += r
        self._b[(state, action)] += (1.0 - r)

    def greedy(self, state, action_space=ACTION_SPACE):
        """Argmax posterior mean a/(a+b)."""
        return max(action_space,
                   key=lambda a: self._a[(state, a)] / (self._a[(state, a)] + self._b[(state, a)]))


class LinUCBPolicy(RoutingPolicy):
    """LinUCB (disjoint) contextual bandit over the 9-dim state features.

    Per action keeps A (d x d, init I) and b (d, init 0); the ridge estimate is
    theta = A^{-1} b and the index is theta . x + alpha * sqrt(x^T A^{-1} x).
    Selection maximises the index; evaluation drops the bonus (theta . x).

    Parameters
    ----------
    alpha : float
        Exploration coefficient on the confidence width.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.label = f"linucb_{alpha}"
        self._A: dict = {}
        self._b: dict = {}

    def _ensure(self, action):
        if action not in self._A:
            self._A[action] = np.identity(_FEATURE_DIM)
            self._b[action] = np.zeros(_FEATURE_DIM)

    def _index(self, action, x, explore):
        self._ensure(action)
        A_inv = np.linalg.inv(self._A[action])
        theta = A_inv @ self._b[action]
        mean = float(theta @ x)
        if not explore:
            return mean
        return mean + self.alpha * float(np.sqrt(x @ A_inv @ x))

    def select(self, state, rng, action_space=ACTION_SPACE):
        """Argmax LinUCB index (mean + confidence width)."""
        x = state_features(state)
        return max(action_space, key=lambda a: self._index(a, x, explore=True))

    def update(self, state, action, reward, next_state=None):
        """Ridge update: A += x x^T, b += r x."""
        self._ensure(action)
        x = state_features(state)
        self._A[action] += np.outer(x, x)
        self._b[action] += float(reward) * x

    def greedy(self, state, action_space=ACTION_SPACE):
        """Argmax expected payoff theta . x (no exploration bonus)."""
        x = state_features(state)
        return max(action_space, key=lambda a: self._index(a, x, explore=False))


class TDQPolicy(RoutingPolicy):
    """Multi-step tabular Q-learning with a TD update (R2).

    Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)], with
    epsilon-greedy exploration during training. gamma=0 recovers a single-step
    (contextual) update with a constant learning rate; gamma>0 propagates value
    from later steps of the session back to earlier routing decisions. `next_state`
    is None at the final step of a session (treated as terminal: target = r).

    Parameters
    ----------
    gamma : float
        Discount factor. 0.0 = single-step; >0 = multi-step credit assignment.
    alpha : float
        TD learning rate in (0, 1].
    epsilon : float
        Exploration probability during training.
    """

    def __init__(self, gamma: float = 0.5, alpha: float = 0.3, epsilon: float = 0.1):
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.label = f"td_gamma{gamma}"
        self._q: dict = defaultdict(float)

    def select(self, state, rng, action_space=ACTION_SPACE):
        """Epsilon-greedy over current Q."""
        if rng.random() < self.epsilon:
            return action_space[int(rng.integers(len(action_space)))]
        return self.greedy(state, action_space)

    def update(self, state, action, reward, next_state=None, action_space=ACTION_SPACE):
        """TD(0) update; bootstrap from max_a' Q(next_state, a') unless terminal."""
        future = 0.0
        if next_state is not None:
            future = max(self._q[(next_state, a)] for a in action_space)
        target = reward + self.gamma * future
        self._q[(state, action)] += self.alpha * (target - self._q[(state, action)])

    def greedy(self, state, action_space=ACTION_SPACE):
        """Argmax Q."""
        return max(action_space, key=lambda a: self._q[(state, a)])


def make_policy(name: str, **kwargs) -> RoutingPolicy:
    """Factory: build a routing policy by name.

    Names: 'epsilon_greedy', 'ucb1', 'thompson', 'linucb', 'td'. kwargs pass the
    policy's hyperparameters (epsilon, c, alpha, gamma).
    """
    builders = {
        "epsilon_greedy": EpsilonGreedyPolicy,
        "ucb1": UCB1Policy,
        "thompson": ThompsonBetaPolicy,
        "linucb": LinUCBPolicy,
        "td": TDQPolicy,
    }
    if name not in builders:
        raise ValueError(f"unknown policy {name!r}; choices: {list(builders)}")
    return builders[name](**kwargs)
