"""
sen_pipeline — multi-agent SEN tutoring pipeline.

This module holds the shared implementation used by the project
notebooks: configuration and environment setup, the LLM interface, core
constants, enums and logging, the theory-based measures, learner profiles,
the prompt system, the agent layer, the reward function, state construction
and routing, the Q-learning RL layer, the episode simulation, and the
evaluation and analysis helpers.


Runtime state
-------------
Mutable and environment-dependent objects (the LLM client, the interaction
logger, learner profiles, the agent registry, the router, the Q-table) are
NOT instantiated at import. They are module-level placeholders set to None,
populated by calling `bootstrap()`. This keeps `import sen_pipeline` free of
side effects and API-key requirements, while still letting functions defined
here resolve those objects from the module namespace at call time.

Typical notebook use::

    import sen_pipeline as sp
    from sen_pipeline import *
    globals().update(sp.bootstrap())

"""
from __future__ import annotations

import json
import os
import pickle
import random
import re
import time
import uuid
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timezone
from enum import Enum, auto
from itertools import product
from pathlib import Path
from typing import Final, Optional, Protocol, TypedDict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)
from scipy.stats import kruskal, mannwhitneyu

# ==========================================================================
# SECTION: RUNTIME STATE
# Placeholders for objects the notebooks own. bootstrap() assigns these; the
# functions below resolve them from this namespace at call time.
# ==========================================================================

groq_client = None            # LLM client (OpenAI-compatible, OpenRouter by default); legacy name kept for notebook compatibility
INTERACTION_LOGGER = None     # InteractionLogger — mutable log of every interaction
ASD_PROFILE = None            # LearnerProfile
DYSLEXIA_PROFILE = None       # LearnerProfile
ADHD_PROFILE = None           # LearnerProfile
PROMPT_BUILDER = None         # PromptBuilder
AGENT_REGISTRY = None         # dict[TutoringStrategy, BaseTutoringAgent]
INTELLIGENT_ROUTER = None     # IntelligentRouter
Q_TABLE = None                # QLearningTable  — mutable learned state


def _require_runtime(name: str):
    """Fetch a runtime singleton, failing loudly if bootstrap() has not run.

    Turns what would otherwise be an opaque `AttributeError: 'NoneType' has
    no attribute ...` three frames deep into an actionable message at the
    call site.
    """
    value = globals().get(name)
    if value is None:
        raise RuntimeError(
            f"sen_pipeline.{name} is not initialised. Call "
            f"sen_pipeline.bootstrap() in the notebook's setup cell before "
            f"using this function."
        )
    return value

# ==========================================================================
# SECTION: CONFIG & ENVIRONMENT
# Phase 0 — project metadata, seeding, directory layout, display config.
# ==========================================================================

class ProjectMetadata(TypedDict):
    """Schema for the project's identifying metadata.

    TypedDict gives static type checkers and IDE autocomplete
    visibility into the expected keys, guarding against a typo
    silently producing a missing field downstream.
    """
    project_title: str
    author: str

PROJECT_META: ProjectMetadata = {
    "project_title": (
        "A Multi-Agent LLM Framework with Reinforcement-Learning Routing "
        "for Personalised Teaching of Learners with Special Educational Needs"
    ),
    "author": "Afoma Theresa Ahumaraeze",
}

def print_project_header(metadata: ProjectMetadata) -> None:
    """Print a concise project header: title and author."""
    print(metadata["project_title"])
    print(f"Author: {metadata['author']}")

GLOBAL_SEED: Final[int] = 42

def set_all_seeds(seed: int = GLOBAL_SEED) -> None:
    """Seed every stochastic library used in this notebook.

    Call this at the start of any cell that involves randomness
    (simulated learner behaviour, noise injection, sampling) to
    ensure that run is reproducible.

    Parameters
    ----------
    seed : int, default GLOBAL_SEED
        The seed value to apply. Defaults to the notebook-wide
        constant, but can be overridden — e.g. to run the same
        simulation under multiple seeds for the paper's "multiple
        random seeds" robustness check (§3.2).

    Returns
    -------
    None
        This function only sets library-level RNG state.

    Raises
    ------
    ValueError
        If a negative seed is supplied, since NumPy's legacy seeding
        API requires a non-negative integer.
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")

    random.seed(seed)
    np.random.seed(seed)

def get_current_seed_info() -> dict[str, int]:
    """Return a small dict confirming the seed currently applied.

    Useful for logging into InteractionLog records later (Phase 1)
    so every exported result can be traced back to the seed that
    produced it.

    Returns
    -------
    dict[str, int]
        A dictionary with the single key "global_seed".
    """
    return {"global_seed": GLOBAL_SEED}

PROJECT_ROOT: Final[Path] = Path.cwd()

PATHS: Final[dict[str, Path]] = {
    "root": PROJECT_ROOT,
    "logs": PROJECT_ROOT / "logs",
    "outputs": PROJECT_ROOT / "outputs",
    "figures": PROJECT_ROOT / "figures",
}

def setup_project_directories(paths: dict[str, Path]) -> dict[str, bool]:
    """Create every directory in `paths` if it does not already exist.

    Parameters
    ----------
    paths : dict[str, Path]
        Mapping of a short name (e.g. "logs") to its target Path.
        The "root" entry is skipped, since it should already exist
        (it is the notebook's own directory).

    Returns
    -------
    dict[str, bool]
        Mapping of directory name to whether it was newly created
        (True) or already existed (False).

    Raises
    ------
    OSError
        If a directory cannot be created due to a permissions issue
        or an invalid path — this is allowed to propagate rather than
        being silently swallowed, since a missing writable directory
        will cause confusing failures many cells later otherwise.
    """
    creation_status: dict[str, bool] = {}

    for name, path in paths.items():
        if name == "root":
            continue
        already_existed = path.exists()
        path.mkdir(parents=True, exist_ok=True)
        creation_status[name] = not already_existed

    return creation_status

def configure_pandas_display() -> None:
    """Set pandas display options for readable notebook output.

    Widens column/row limits so evaluation tables (e.g. Phase 11's
    per-learner-type comparisons) aren't silently truncated, and
    fixes float precision so reward/Q-value tables are comparable
    at a glance rather than showing inconsistent decimal places.

    Returns
    -------
    None
    """
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda x: f"{x:0.4f}")

def configure_matplotlib_defaults() -> None:
    """Set matplotlib style and figure-size defaults for this notebook.

    Uses matplotlib's built-in style sheets only (no seaborn), which
    is sufficient for the line plots, heatmaps, and bar charts planned
    in Phase 12.

    Returns
    -------
    None
    """
    plt.style.use("seaborn-v0_8-whitegrid")  # bundled matplotlib style; no seaborn import required
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["savefig.bbox"] = "tight"

def configure_warning_filters() -> None:
    """Apply a narrow, explicit warning filter.

    Suppresses only FutureWarning and DeprecationWarning categories,
    which are typically noise from library internals rather than
    signals of a bug in this notebook's own code. All other warning
    categories (e.g. RuntimeWarning, UserWarning) are left visible,
    since those more often indicate a real issue worth investigating.

    Returns
    -------
    None
    """
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

def check_project_metadata() -> tuple[bool, str]:
    """Verify PROJECT_META exists and every field is non-empty.

    Returns
    -------
    tuple[bool, str]
        (passed, message) — message explains failure if passed is False.
    """
    required_keys = (
        "project_title", "author",
    )
    missing_or_empty = [
        key for key in required_keys
        if key not in PROJECT_META or not str(PROJECT_META[key]).strip()
    ]
    if missing_or_empty:
        return False, f"Missing/empty PROJECT_META fields: {missing_or_empty}"
    return True, "All PROJECT_META fields populated."

def check_reproducibility_seeding() -> tuple[bool, str]:
    """Verify set_all_seeds() produces reproducible output.

    Draws one value from `random` and one from `numpy`, re-seeds,
    and confirms the same values are produced again — a direct test
    of reproducibility rather than just checking the seed variable
    exists.

    Returns
    -------
    tuple[bool, str]
        (passed, message).
    """
    set_all_seeds(GLOBAL_SEED)
    first_random, first_numpy = random.random(), np.random.rand()

    set_all_seeds(GLOBAL_SEED)
    second_random, second_numpy = random.random(), np.random.rand()

    if first_random != second_random or first_numpy != second_numpy:
        return False, "Seeding is not reproducible across repeated calls."
    return True, f"Seeding reproducible (GLOBAL_SEED={GLOBAL_SEED})."

def check_directory_structure() -> tuple[bool, str]:
    """Verify every non-root PATHS entry exists and is writable.

    Returns
    -------
    tuple[bool, str]
        (passed, message).
    """
    problems: list[str] = []
    for name, path in PATHS.items():
        if name == "root":
            continue
        if not path.exists():
            problems.append(f"{name} does not exist: {path}")
            continue
        probe_file = path / ".write_test"
        try:
            probe_file.touch()
            probe_file.unlink()
        except OSError:
            problems.append(f"{name} exists but is not writable: {path}")

    if problems:
        return False, "; ".join(problems)
    return True, "All directories exist and are writable."

def check_display_configuration() -> tuple[bool, str]:
    """Verify pandas/matplotlib configuration was applied.

    Returns
    -------
    tuple[bool, str]
        (passed, message).
    """
    expected_width = 120
    actual_width = pd.get_option("display.width")
    if actual_width != expected_width:
        return False, f"pandas display.width is {actual_width}, expected {expected_width}."
    return True, "pandas/matplotlib configuration confirmed applied."

def run_phase0_verification() -> bool:
    """Run all Phase 0 checks and print a pass/fail checklist.

    Returns
    -------
    bool
        True if every check passed, False if any check failed.
    """
    checks = (
        ("Project metadata", check_project_metadata),
        ("Reproducibility seeding", check_reproducibility_seeding),
        ("Directory structure", check_directory_structure),
        ("Display configuration", check_display_configuration),
    )

    print("PHASE 0 VERIFICATION CHECKPOINT")

    all_passed = True
    for label, check_fn in checks:
        passed, message = check_fn()
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {label}")
        print(f"       {message}")
        all_passed = all_passed and passed

    if all_passed:
        print("All Phase 0 checks passed.")
    else:
        print("One or more checks FAILED. Resolve before proceeding.")

    return all_passed


# ==========================================================================
# SECTION: LLM INTERFACE
# Phase 1 — LLM client configuration and the retrying query wrapper.
# ==========================================================================

def get_llm_api_key() -> str:
    """Read the LLM API key from the environment (OpenRouter by default).

    Deliberately does not accept a hardcoded fallback string, so a
    missing key fails loudly here rather than silently later inside
    a retry loop three phases from now.

    Returns
    -------
    str
        The API key value.

    Raises
    ------
    RuntimeError
        If no LLM API key is set (OPENROUTER_API_KEY, or the LLM_API_KEY /
        GROQ_API_KEY fallbacks), with an explanation of how to set it.
    """
    for _var in ("OPENROUTER_API_KEY", "LLM_API_KEY", "GROQ_API_KEY"):
        api_key = os.environ.get(_var)
        if api_key:
            return api_key
    raise RuntimeError(
        "No LLM API key found. Set OPENROUTER_API_KEY (preferred), e.g. in a terminal:\n"
        "  export OPENROUTER_API_KEY='sk-or-...'          (macOS/Linux)\n"
        "  setx OPENROUTER_API_KEY \"sk-or-...\"           (Windows)\n"
        "then restart Jupyter so the new environment variable is picked up.\n"
        "(LLM_API_KEY and GROQ_API_KEY are also accepted as fallbacks.)"
    )




def get_llm_base_url() -> str:
    """Base URL for the OpenAI-compatible endpoint.

    Defaults to OpenRouter. Override with the LLM_BASE_URL environment
    variable to point at a different gateway or a locally-served model
    (e.g. a vLLM server at http://localhost:8000/v1).
    """
    return os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")

@dataclass(frozen=True)
class LLMConfig:
    """Configuration for all LLM (OpenAI-compatible) API calls.

    frozen=True makes this immutable after creation, which prevents
    an agent somewhere in Phase 6 from accidentally mutating the
    shared model configuration mid-run.

    Attributes
    ----------
    model : str
        LLM model identifier. Defaults to
        "meta-llama/llama-3.1-8b-instruct" on OpenRouter, chosen for low
        latency. Override with the LLM_MODEL environment variable.
    temperature : float
        Sampling temperature. 0.7 balances response variety (useful
        for a tutoring system that shouldn't sound robotic) against
        determinism.
    max_tokens : int
        Upper bound on response length, keeping agent responses
        concise and Phase 10 simulation runtime predictable.
    timeout_seconds : float
        Per-request timeout before treating a call as failed.
    max_retries : int
        Number of retry attempts on transient failures (defined
        fully in wrapper, not here).
    """
    model: str = field(default_factory=lambda: os.environ.get(
        "LLM_MODEL", "meta-llama/llama-3.1-8b-instruct"))
    # Keep the model fixed across all conditions so results stay comparable.
    temperature: float = 0.7
    max_tokens: int = 512
    timeout_seconds: float = 15.0
    max_retries: int = 3

LLM_CONFIG: Final[LLMConfig] = LLMConfig()

def test_llm_connection(client: OpenAI, config: LLMConfig) -> tuple[bool, str, float]:
    """Send a minimal test request to confirm the LLM client works.

    Parameters
    ----------
    client : OpenAI-compatible client
        The instantiated LLM client to test.
    config : LLMConfig
        Configuration specifying which model to test against.

    Returns
    -------
    tuple[bool, str, float]
        (success, response_text_or_error, latency_seconds).
    """
    import time

    start = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=[{"role": "user", "content": "Respond with exactly: OK"}],
            temperature=0.0,
            max_tokens=10,
            timeout=config.timeout_seconds,
        )
        latency = time.perf_counter() - start
        reply_text = response.choices[0].message.content.strip()
        return True, reply_text, latency
    except Exception as exc:  # noqa: BLE001 — deliberately broad for a connectivity smoke test
        latency = time.perf_counter() - start
        return False, f"{type(exc).__name__}: {exc}", latency

class LLMQueryError(Exception):
    """Raised when query_llm() exhausts all retries or hits a
    non-retryable error.

    Wrapping the original exception in a project-specific error type
    means every later cell can catch one thing (LLMQueryError) rather
    than needing to know about every individual LLM exception class.
    """

    def __init__(self, message: str, original_exception: Optional[Exception] = None) -> None:
        super().__init__(message)
        self.original_exception = original_exception

_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
)

_NON_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    AuthenticationError,
    BadRequestError,
)

def query_llm(
    prompt: str,
    system_prompt: Optional[str] = None,
    config: LLMConfig = LLM_CONFIG,
    client: Optional[OpenAI] = None,
) -> str:
    """Send a prompt to the LLM and return the response text, with
    automatic retry on transient failures.

    Parameters
    ----------
    prompt : str
        The user-role message content to send.
    system_prompt : str, optional
        If provided, sent as a system-role message before the user
        prompt — used later by agents to inject role/persona and
        SEN-specific instructions (Phase 4, Phase 6).
    config : LLMConfig, default LLM_CONFIG
        Model, temperature, token limit, timeout, and retry settings.
        Defaults to the notebook-wide config, but callers
        may override for a specific use case if ever needed.
    client : OpenAI-compatible client, default groq_client
        The LLM client instance to use. Defaults to the single
        shared client.

    Returns
    -------
    str
        The text content of the model's response, stripped of
        leading/trailing whitespace.

    Raises
    ------
    LLMQueryError
        If a non-retryable error occurs, or if all retry attempts
        are exhausted on a retryable error. The original exception
        is attached as `.original_exception` for debugging.
    """
    # Resolved at call time, not def time: groq_client is created by
    # bootstrap() and would otherwise be captured as None at import.
    if client is None:
        client = _require_runtime('groq_client')
    messages: list[dict[str, str]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    last_exception: Optional[Exception] = None

    for attempt in range(1, config.max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=config.model,
                messages=messages,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                timeout=config.timeout_seconds,
            )
            return response.choices[0].message.content.strip()

        except _NON_RETRYABLE_EXCEPTIONS as exc:
            # Fail immediately — retrying won't fix a bad API key or
            # a malformed request.
            raise LLMQueryError(
                f"Non-retryable LLM error on attempt {attempt}: "
                f"{type(exc).__name__}: {exc}",
                original_exception=exc,
            ) from exc

        except _RETRYABLE_EXCEPTIONS as exc:
            last_exception = exc
            if attempt < config.max_retries:
                # Exponential backoff: 1s, 2s, 4s, ... capped at 10s
                # so a long-running simulation doesn't stall too long
                # on any single retry.
                backoff_seconds = min(2 ** (attempt - 1), 10)
                time.sleep(backoff_seconds)
                continue
            # Final attempt failed — fall through to raise below.

        except APIStatusError as exc:
            # Catch-all for other LLM API errors (e.g. server-side
            # 5xx). Treated as retryable, since these are usually
            # transient, but logged distinctly for visibility.
            last_exception = exc
            if attempt < config.max_retries:
                backoff_seconds = min(2 ** (attempt - 1), 10)
                time.sleep(backoff_seconds)
                continue

    raise LLMQueryError(
        f"Exhausted all {config.max_retries} retry attempts. "
        f"Last error: {type(last_exception).__name__}: {last_exception}",
        original_exception=last_exception,
    )

def query_llm_with_diagnostics(
    prompt: str,
    system_prompt: Optional[str] = None,
    config: LLMConfig = LLM_CONFIG,
    client: Optional[OpenAI] = None,
) -> dict[str, object]:
    """Like query_llm(), but returns timing and success metadata
    alongside the response — used here only for testing this cell.

    Parameters
    ----------
    prompt : str
        The user-role message content to send.
    system_prompt : str, optional
        Optional system-role instruction.
    config : LLMConfig, default LLM_CONFIG
        Model/request configuration.
    client : OpenAI-compatible client, default groq_client
        The LLM client instance to use.

    Returns
    -------
    dict[str, object]
        Keys: "success" (bool), "response_or_error" (str),
        "latency_seconds" (float).
    """
    # Resolved at call time, not def time: groq_client is created by
    # bootstrap() and would otherwise be captured as None at import.
    if client is None:
        client = _require_runtime('groq_client')
    start = time.perf_counter()
    try:
        result = query_llm(prompt, system_prompt=system_prompt, config=config, client=client)
        latency = time.perf_counter() - start
        return {"success": True, "response_or_error": result, "latency_seconds": latency}
    except LLMQueryError as exc:
        latency = time.perf_counter() - start
        return {"success": False, "response_or_error": str(exc), "latency_seconds": latency}


# ==========================================================================
# SECTION: CONSTANTS, ENUMS & LOGGING
# Phase 1 — project-wide enums, reward weights, interaction logger.
# ==========================================================================

class LearnerType(Enum):
    """The three SEN learner categories this framework specialises
    ELA Tutor's architecture for.

    Values are lowercase strings (not auto()) so they serialise
    cleanly to CSV/JSON in later logging and evaluation exports
    without needing a separate mapping step.
    """
    ASD = "asd"
    DYSLEXIA = "dyslexia"
    ADHD = "adhd"

class TutoringStrategy(Enum):
    """The router's selectable actions — i.e. the RL action space and the keys of the agent registry.

    The first four mirror ELA Tutor's original agent set (Tables 5-8).
    The final three are this framework's SEN-specialised additions.
    EthicalAgent is intentionally not represented here — see module
    docstring above.
    """
    PEDAGOGICAL = "pedagogical"        # ELA Tutor original (Table 5)
    TECHNICAL = "technical"            # ELA Tutor original (Table 6)
    ANALYSIS = "analysis"              # ELA Tutor original (Table 7)
    EMPATHIC = "empathic"              # ELA Tutor original (Table 8)
    ASD_SPECIALIZED = "asd_specialized"
    DYSLEXIA_SPECIALIZED = "dyslexia_specialized"
    ADHD_SPECIALIZED = "adhd_specialized"

@dataclass(frozen=True)
class RewardConfig:
    """Weights for the multidimensional reward function
    (fully implemented in calculate_theory_grounded_reward()).

    frozen=True prevents accidental mutation mid-notebook — if you
    want to run a sensitivity analysis with different weights
    (Phase 10, the main RL simulation condition), construct a *new* RewardConfig instance
    rather than modifying this one, so the original
    configuration is never silently lost.

    Attributes
    ----------
    learning_gain_weight : float
        Weight on estimated learning gain.
    cognitive_load_weight : float
        Weight on Cognitive Load Theory alignment.
    scaffolding_weight : float
        Weight on Scaffolding Theory quality.
    zpd_weight : float
        Weight on Zone of Proximal Development alignment.
    engagement_weight : float
        Weight on Self-Determination Theory / engagement score.
    sen_compliance_weight : float
        Weight on SEN/UDL guideline adherence.

    Notes
    -----
    Weights are literature-justified defaults, prioritising learning
    gain and cognitive load appropriateness (0.25 each) as the two
    most directly evidence-linked outcomes, with SEN compliance
    weighted lowest (0.05) not because it matters least, but because
    it is treated primarily as a pass/fail gate (via the Ethical
    Agent) rather than a graded reward dimension — most of its
    influence enters the system through validation, not the reward
    scalar. The reward function itself is defined in
    calculate_theory_grounded_reward().
    """
    learning_gain_weight: float = 0.25
    cognitive_load_weight: float = 0.25
    scaffolding_weight: float = 0.20
    zpd_weight: float = 0.15
    engagement_weight: float = 0.10
    sen_compliance_weight: float = 0.05

    def __post_init__(self) -> None:
        """Validate that weights sum to 1.0 (within floating-point
        tolerance) immediately on construction, so a typo in a weight
        is caught here rather than producing a silently miscalibrated
        reward scalar three phases later.

        Raises
        ------
        ValueError
            If the weights do not sum to 1.0 within a small tolerance.
        """
        total = (
            self.learning_gain_weight
            + self.cognitive_load_weight
            + self.scaffolding_weight
            + self.zpd_weight
            + self.engagement_weight
            + self.sen_compliance_weight
        )
        if not (0.999 <= total <= 1.001):
            raise ValueError(
                f"RewardConfig weights must sum to 1.0, got {total:.4f}. "
                f"Check for a typo in one of the six weight fields."
            )

    def as_dict(self) -> dict[str, float]:
        """Return the six weights as a plain dict, keyed to match the
        RewardComponents field names.

        Returns
        -------
        dict[str, float]
            Mapping of component name to its weight.
        """
        return {
            "learning_gain": self.learning_gain_weight,
            "cognitive_load": self.cognitive_load_weight,
            "scaffolding": self.scaffolding_weight,
            "zpd": self.zpd_weight,
            "engagement": self.engagement_weight,
            "sen_compliance": self.sen_compliance_weight,
        }

REWARD_CONFIG: Final[RewardConfig] = RewardConfig()

@dataclass
class InteractionLog:
    """A single logged interaction, from query through (eventually)
    reward and Q-update.

    Most fields are Optional and default to None, since a single
    interaction is often logged incrementally across multiple phases
    of the pipeline (e.g. an agent logs its response before the
    reward function or RL Meta-Agent exist yet in earlier notebook
    runs during development).

    Attributes
    ----------
    log_id : str
        Unique identifier for this log entry, auto-generated.
    timestamp : str
        ISO-8601 UTC timestamp of when this entry was created.
    episode_id : int, optional
        Which simulation episode this belongs to (Phase 10). None
        for standalone smoke tests outside the simulation loop.
    learner_type : str, optional
        The LearnerType value (e.g. "asd") this interaction concerns.
    query_text : str, optional
        The learner's (simulated or test) query.
    knowledge_level : str, optional
        Inferred knowledge level component of TutoringState (Phase 8).
    emotional_state : str, optional
        Inferred emotional state component of TutoringState (Phase 8).
    selected_strategy : str, optional
        The TutoringStrategy value chosen by the router.
    decision_basis : str, optional
        Either "heuristic" or "rl_policy" — which mechanism made the
        routing decision (Phase 9).
    agent_name : str, optional
        Name of the agent class that generated the response.
    response_text : str, optional
        The agent's generated response.
    response_latency_seconds : float, optional
        Wall-clock time for the LLM call that produced response_text.
    reward : float, optional
        The scalar reward from the multidimensional reward function
        (Phase 7), once computed.
    reward_breakdown : dict, optional
        Per-component reward contributions (learning_gain,
        cognitive_load, scaffolding, zpd, engagement, sen_compliance),
        for transparency in evaluation (Phase 11).
    q_score_after_update : float, optional
        The Q-value for (state, action) immediately after this
        interaction's update (Phase 9).
    notes : str, optional
        Free-text field for anything that doesn't fit elsewhere
        (e.g. "smoke test", "forced failure test").
    """
    log_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    episode_id: Optional[int] = None
    learner_type: Optional[str] = None
    query_text: Optional[str] = None
    knowledge_level: Optional[str] = None
    emotional_state: Optional[str] = None
    selected_strategy: Optional[str] = None
    decision_basis: Optional[str] = None
    agent_name: Optional[str] = None
    response_text: Optional[str] = None
    response_latency_seconds: Optional[float] = None
    reward: Optional[float] = None
    reward_breakdown: Optional[dict] = None
    q_score_after_update: Optional[float] = None
    notes: Optional[str] = None

class InteractionLogger:
    """Accumulates InteractionLog records in memory and can persist
    them to CSV in PATHS["logs"].

    Kept as a class (rather than a bare module-level list) so that
    save/export behaviour travels with the data, and so a fresh
    logger can be instantiated per experiment run if ever needed
    (e.g. one logger for the RL run, a separate one for the
    heuristic-only baseline in Phase 10).
    """

    def __init__(self) -> None:
        self._records: list[InteractionLog] = []

    def log(self, **kwargs: object) -> InteractionLog:
        """Create and store a new InteractionLog entry.

        Parameters
        ----------
        **kwargs
            Any subset of InteractionLog's fields (other than log_id
            and timestamp, which are always auto-generated).

        Returns
        -------
        InteractionLog
            The record that was created and stored, in case the
            caller wants to reference it (e.g. to update it later
            is not supported — see Notes).

        Notes
        -----
        Records are immutable once logged, by convention (not
        enforced at the type level, to keep this simple). A later
        stage of the same interaction (e.g. reward computed after
        the agent responds) should call .log() again with the same
        episode_id rather than mutating a prior entry, so the full
        history of an interaction's progression is preserved rather
        than overwritten.
        """
        entry = InteractionLog(**kwargs)
        self._records.append(entry)
        return entry

    def to_dataframe(self) -> pd.DataFrame:
        """Return all logged records as a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            One row per InteractionLog, columns matching its fields.
        """
        if not self._records:
            return pd.DataFrame(columns=[f.name for f in InteractionLog.__dataclass_fields__.values()])
        return pd.DataFrame([asdict(record) for record in self._records])

    def save_to_csv(self, filename: str = "interaction_log.csv") -> "Path":
        """Persist all logged records to CSV in PATHS['logs'].

        Parameters
        ----------
        filename : str, default "interaction_log.csv"
            Name of the CSV file within PATHS['logs'].

        Returns
        -------
        Path
            Full path the CSV was written to.
        """
        output_path = PATHS["logs"] / filename
        self.to_dataframe().to_csv(output_path, index=False)
        return output_path

    def __len__(self) -> int:
        return len(self._records)

def check_llm_query_wrapper() -> tuple[bool, str]:
    """Verify query_llm() works, not just the raw client
    tested in the LLM interface — confirms the retry/error-handling layer
    agents will actually use is functional.

    Returns
    -------
    tuple[bool, str]
        (passed, message).
    """
    try:
        response = query_llm(
            prompt="Reply with exactly one word: Confirmed",
            config=LLMConfig(temperature=0.0, max_tokens=10),
        )
        if not response or not isinstance(response, str):
            return False, f"query_llm() returned unexpected value: {response!r}"
        return True, f"query_llm() responded: {response!r}"
    except LLMQueryError as exc:
        return False, f"query_llm() raised LLMQueryError: {exc}"

def check_enums_and_reward_config() -> tuple[bool, str]:
    """Verify LearnerType, TutoringStrategy, and REWARD_CONFIG
    are intact and correctly sized.

    Returns
    -------
    tuple[bool, str]
        (passed, message).
    """
    problems: list[str] = []
    if len(LearnerType) != 3:
        problems.append(f"LearnerType has {len(LearnerType)} members, expected 3")
    if len(TutoringStrategy) != 7:
        problems.append(f"TutoringStrategy has {len(TutoringStrategy)} members, expected 7")

    weight_total = sum(REWARD_CONFIG.as_dict().values())
    if not (0.999 <= weight_total <= 1.001):
        problems.append(f"REWARD_CONFIG weights sum to {weight_total:.4f}, expected 1.0")

    if problems:
        return False, "; ".join(problems)
    return True, "LearnerType, TutoringStrategy, and REWARD_CONFIG all intact."

def check_logger_round_trip() -> tuple[bool, str]:
    """Verify a log-and-retrieve cycle through INTERACTION_LOGGER works — logs one new marker entry and confirms it is
    retrievable via to_dataframe().

    Returns
    -------
    tuple[bool, str]
        (passed, message).
    """
    records_before = len(INTERACTION_LOGGER)
    marker_id = str(uuid.uuid4())[:8]

    INTERACTION_LOGGER.log(
        notes=f"logger verification marker: {marker_id}",
    )

    records_after = len(INTERACTION_LOGGER)
    if records_after != records_before + 1:
        return False, (
            f"Expected record count to increase by 1 "
            f"(was {records_before}, now {records_after})."
        )

    df = INTERACTION_LOGGER.to_dataframe()
    marker_found = df["notes"].astype(str).str.contains(marker_id).any()
    if not marker_found:
        return False, "Logged marker entry not found in to_dataframe() output."

    return True, "Logger round-trip (log -> to_dataframe) confirmed working."

def run_phase1_verification() -> bool:
    """Run all Phase 1 checks and print a pass/fail checklist.

    Returns
    -------
    bool
        True if every check passed, False if any check failed.
    """
    checks = (
        ("LLM query wrapper", check_llm_query_wrapper),
        ("Enums & reward config", check_enums_and_reward_config),
        ("Logger round-trip", check_logger_round_trip),
    )

    print("PHASE 1 VERIFICATION CHECKPOINT")

    all_passed = True
    for label, check_fn in checks:
        passed, message = check_fn()
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {label}")
        print(f"       {message}")
        all_passed = all_passed and passed

    if all_passed:
        print("All Phase 1 checks passed.")
    else:
        print("One or more checks FAILED. Resolve before proceeding.")

    return all_passed


# ==========================================================================
# SECTION: THEORY MODULES
# Phase 2 — CLT, Scaffolding, ZPD, UDL, SDT + integration test.
# ==========================================================================

class HasCognitiveLoadThreshold(Protocol):
    """Structural type describing the one attribute this module needs
    from a learner profile, without depending on the full
    LearnerProfile class (defined later).

    Using a Protocol here means this cell has zero import dependency
    on Phase 3 — it only requires that whatever object is passed in
    has a `cognitive_load_threshold: float` attribute, which
    LearnerProfile will satisfy once it exists.
    """
    cognitive_load_threshold: float

@dataclass(frozen=True)
class CognitiveLoadResult:
    """Result of a cognitive load assessment.

    Attributes
    ----------
    load_score : float
        Estimated cognitive load of the text, on a 0-1 scale, where
        0 is minimal load (short, simple, familiar) and 1 is maximal
        load (long, dense, complex).
    exceeds_threshold : bool
        Whether load_score exceeds the learner's stated threshold.
    contributing_factors : dict[str, float]
        Sub-scores that were combined into load_score, for
        transparency and debugging (e.g. in integration
        test and later in reward breakdowns).
    """
    load_score: float
    exceeds_threshold: bool
    contributing_factors: dict[str, float]

def _sentence_length_score(text: str) -> float:
    """Estimate load contribution from average sentence length.

    Longer sentences require holding more information in working
    memory before the sentence resolves — a core CLT concern.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score; 0 for short sentences (<= 8 words average),
        1 for long sentences (>= 30 words average), linear between.
    """
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    if not sentences:
        return 0.0
    word_counts = [len(s.split()) for s in sentences]
    avg_length = sum(word_counts) / len(word_counts)
    return min(max((avg_length - 8) / (30 - 8), 0.0), 1.0)

def _lexical_density_score(text: str) -> float:
    """Estimate load contribution from vocabulary complexity, using
    average word length as a lightweight proxy for less-common,
    higher-load vocabulary.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score; 0 for simple vocabulary (avg word length <= 4
        characters), 1 for dense vocabulary (avg word length >= 8
        characters), linear between.
    """
    words = re.findall(r"[a-zA-Z']+", text)
    if not words:
        return 0.0
    avg_word_length = sum(len(w) for w in words) / len(words)
    return min(max((avg_word_length - 4) / (8 - 4), 0.0), 1.0)

def _concept_density_score(text: str, concept_markers: tuple[str, ...] = (
    "because", "therefore", "however", "although", "furthermore",
    "consequently", "meanwhile", "whereas", "in addition", "on the other hand",
)) -> float:
    """Estimate load contribution from logical/conceptual connectives.

    A high density of connective phrases signals multiple linked
    ideas presented at once — each additional linkage is another
    relationship the learner must hold in mind simultaneously.

    Parameters
    ----------
    text : str
        The response text to assess.
    concept_markers : tuple[str, ...]
        Connective phrases indicating linked ideas.

    Returns
    -------
    float
        0-1 score; scales with marker count relative to text length,
        capped at 1.0.
    """
    text_lower = text.lower()
    marker_count = sum(text_lower.count(marker) for marker in concept_markers)
    word_count = max(len(text.split()), 1)
    density_per_100_words = (marker_count / word_count) * 100
    return min(density_per_100_words / 5.0, 1.0)

def estimate_cognitive_load(
    text: str,
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Estimate the overall cognitive load of a piece of text.

    Parameters
    ----------
    text : str
        The response text to assess.
    weights : dict[str, float], optional
        Relative weighting of the three sub-scores. Defaults to
        equal weighting (1/3 each) if not provided.

    Returns
    -------
    tuple[float, dict[str, float]]
        (overall_load_score, sub_score_breakdown), where
        overall_load_score is a 0-1 weighted combination and
        sub_score_breakdown has keys "sentence_length",
        "lexical_density", "concept_density".

    Raises
    ------
    ValueError
        If text is empty or whitespace-only.
    """
    if not text or not text.strip():
        raise ValueError("Cannot estimate cognitive load of empty text.")

    if weights is None:
        weights = {"sentence_length": 1 / 3, "lexical_density": 1 / 3, "concept_density": 1 / 3}

    sub_scores = {
        "sentence_length": _sentence_length_score(text),
        "lexical_density": _lexical_density_score(text),
        "concept_density": _concept_density_score(text),
    }

    overall = sum(sub_scores[key] * weights[key] for key in sub_scores)
    return round(overall, 4), sub_scores

def assess_cognitive_load_for_learner(
    text: str,
    learner_profile: HasCognitiveLoadThreshold,
) -> CognitiveLoadResult:
    """Assess text against a specific learner's cognitive load
    threshold.

    Parameters
    ----------
    text : str
        The response text to assess.
    learner_profile : HasCognitiveLoadThreshold
        Any object exposing a `cognitive_load_threshold: float`
        attribute (satisfied by LearnerProfile once Phase 3 exists).

    Returns
    -------
    CognitiveLoadResult
        The load score, whether it exceeds the learner's threshold,
        and the contributing sub-scores.
    """
    load_score, sub_scores = estimate_cognitive_load(text)
    exceeds = load_score > learner_profile.cognitive_load_threshold
    return CognitiveLoadResult(
        load_score=load_score,
        exceeds_threshold=exceeds,
        contributing_factors=sub_scores,
    )

@dataclass(frozen=True)
class _MockLearnerProfile:
    """Minimal stand-in satisfying HasCognitiveLoadThreshold, used
    only for this cell's verification. Deleted from scope implicitly
    once the notebook moves on — Phase 3 will define the real
    LearnerProfile with this and many other fields.
    """
    cognitive_load_threshold: float

class HasScaffoldingRequirement(Protocol):
    """Structural type describing the one attribute this module needs
    from a learner profile, without depending on the full
    LearnerProfile class (defined later).
    """
    scaffolding_requirement: float

class ScaffoldingLevel(Enum):
    """Categorical banding of a continuous scaffolding score, used
    for readable reporting in later evaluation tables (Phase 11)
    where a category is more interpretable than a raw float.
    """
    MINIMAL = "minimal"
    MODERATE = "moderate"
    HIGH = "high"

@dataclass(frozen=True)
class ScaffoldingResult:
    """Result of a scaffolding assessment.

    Attributes
    ----------
    scaffolding_score : float
        Estimated scaffolding level of the text, on a 0-1 scale,
        where 0 is unsupported (bare explanation, no structure) and
        1 is heavily scaffolded (stepped, exemplified, guided).
    scaffolding_level : ScaffoldingLevel
        Categorical banding of scaffolding_score.
    meets_requirement : bool
        Whether scaffolding_score meets or exceeds the learner's
        stated requirement.
    contributing_factors : dict[str, float]
        Sub-scores combined into scaffolding_score, for transparency.
    """
    scaffolding_score: float
    scaffolding_level: ScaffoldingLevel
    meets_requirement: bool
    contributing_factors: dict[str, float]

def _structural_markers_score(text: str) -> float:
    """Estimate scaffolding from step/sequence structure.

    Numbered lists, bullet points, and sequence words ("first",
    "next", "then", "finally") signal a broken-down, step-by-step
    presentation rather than a single dense explanation.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score based on count of structural markers relative to
        text length.
    """
    sequence_words = (
        "first", "second", "third", "next", "then", "after that",
        "finally", "step 1", "step 2", "step 3", "to begin",
    )
    text_lower = text.lower()
    sequence_count = sum(text_lower.count(word) for word in sequence_words)

    numbered_list_count = len(re.findall(r"^\s*\d+[.)]\s", text, re.MULTILINE))
    bullet_count = len(re.findall(r"^\s*[-*•]\s", text, re.MULTILINE))

    total_markers = sequence_count + numbered_list_count + bullet_count
    word_count = max(len(text.split()), 1)
    markers_per_100_words = (total_markers / word_count) * 100

    return min(markers_per_100_words / 4.0, 1.0)

def _worked_example_score(text: str) -> float:
    """Estimate scaffolding from presence of worked examples.

    Concrete examples reduce the gap between an abstract explanation
    and the learner's own application of it — a core scaffolding
    technique.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score; 1.0 if at least one example marker is present,
        scaled up slightly for multiple examples, capped at 1.0.
    """
    example_markers = (
        "for example", "for instance", "such as", "let's say",
        "imagine", "consider this", "here's an example",
    )
    text_lower = text.lower()
    example_count = sum(text_lower.count(marker) for marker in example_markers)
    return min(example_count / 2.0, 1.0)

def _guiding_language_score(text: str) -> float:
    """Estimate scaffolding from guiding/questioning language that
    invites the learner into the reasoning process, rather than only
    stating conclusions.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score based on count of guiding phrases relative to
        text length.
    """
    guiding_phrases = (
        "what do you think", "can you see", "notice that", "try to",
        "let's break this down", "does that make sense", "you can",
        "let's work through", "together we'll",
    )
    text_lower = text.lower()
    guiding_count = sum(text_lower.count(phrase) for phrase in guiding_phrases)
    word_count = max(len(text.split()), 1)
    guiding_per_100_words = (guiding_count / word_count) * 100

    return min(guiding_per_100_words / 3.0, 1.0)

def estimate_scaffolding(
    text: str,
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Estimate the overall scaffolding level of a piece of text.

    Parameters
    ----------
    text : str
        The response text to assess.
    weights : dict[str, float], optional
        Relative weighting of the three sub-scores. Defaults to
        equal weighting (1/3 each).

    Returns
    -------
    tuple[float, dict[str, float]]
        (overall_scaffolding_score, sub_score_breakdown), with keys
        "structural_markers", "worked_examples", "guiding_language".

    Raises
    ------
    ValueError
        If text is empty or whitespace-only.
    """
    if not text or not text.strip():
        raise ValueError("Cannot estimate scaffolding of empty text.")

    if weights is None:
        weights = {"structural_markers": 1 / 3, "worked_examples": 1 / 3, "guiding_language": 1 / 3}

    sub_scores = {
        "structural_markers": _structural_markers_score(text),
        "worked_examples": _worked_example_score(text),
        "guiding_language": _guiding_language_score(text),
    }

    overall = sum(sub_scores[key] * weights[key] for key in sub_scores)
    return round(overall, 4), sub_scores

def _band_scaffolding_level(score: float) -> ScaffoldingLevel:
    """Convert a continuous scaffolding score into a categorical band.

    Parameters
    ----------
    score : float
        Scaffolding score in [0, 1].

    Returns
    -------
    ScaffoldingLevel
        MINIMAL if score < 0.33, MODERATE if < 0.66, else HIGH.
    """
    if score < 0.33:
        return ScaffoldingLevel.MINIMAL
    if score < 0.66:
        return ScaffoldingLevel.MODERATE
    return ScaffoldingLevel.HIGH

def assess_scaffolding_for_learner(
    text: str,
    learner_profile: HasScaffoldingRequirement,
) -> ScaffoldingResult:
    """Assess text against a specific learner's scaffolding
    requirement.

    Parameters
    ----------
    text : str
        The response text to assess.
    learner_profile : HasScaffoldingRequirement
        Any object exposing a `scaffolding_requirement: float`
        attribute (satisfied by LearnerProfile once Phase 3 exists).

    Returns
    -------
    ScaffoldingResult
        The scaffolding score, its categorical band, whether it
        meets the learner's requirement, and contributing sub-scores.
    """
    score, sub_scores = estimate_scaffolding(text)
    meets_requirement = score >= learner_profile.scaffolding_requirement
    return ScaffoldingResult(
        scaffolding_score=score,
        scaffolding_level=_band_scaffolding_level(score),
        meets_requirement=meets_requirement,
        contributing_factors=sub_scores,
    )

@dataclass(frozen=True)
class _MockScaffoldingProfile:
    """Minimal stand-in satisfying HasScaffoldingRequirement, used
    only for this cell's verification. Real LearnerProfile arrives
    in Phase 3."""
    scaffolding_requirement: float

class KnowledgeLevel(Enum):
    """A learner's inferred knowledge level for a given topic.

    Defined here, in Phase 2, rather than in Phase 8, because ZPD
    alignment needs it first. the reward function (TutoringState) will import
    this enum rather than redefining it, keeping one definition for
    a concept used across two phases.
    """
    BASIC = "basic"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"

class ZPDZone(Enum):
    """Categorical classification of where a response's difficulty
    falls relative to a learner's ideal challenge range.
    """
    TOO_EASY = "too_easy"
    IN_ZPD = "in_zpd"
    TOO_HARD = "too_hard"

_ZPD_RANGES: dict[KnowledgeLevel, tuple[float, float]] = {
    KnowledgeLevel.BASIC: (0.00, 0.40),
    KnowledgeLevel.INTERMEDIATE: (0.30, 0.70),
    KnowledgeLevel.ADVANCED: (0.55, 1.00),
}

@dataclass(frozen=True)
class ZPDResult:
    """Result of a ZPD alignment assessment.

    Attributes
    ----------
    difficulty_score : float
        Estimated difficulty of the text, 0-1 scale (proxied via
        cognitive load estimate — see module docstring).
    zone : ZPDZone
        Categorical classification: too easy, in the ZPD, or too hard.
    alignment_score : float
        0-1 score, 1.0 meaning the difficulty sits squarely in the
        middle of the learner's ideal range, decreasing toward the
        edges and further still outside the range. Used directly by
        the reward function (calculate_theory_grounded_reward()).
    ideal_range : tuple[float, float]
        The (lower, upper) difficulty bounds used for this learner's
        knowledge level, for transparency.
    """
    difficulty_score: float
    zone: ZPDZone
    alignment_score: float
    ideal_range: tuple[float, float]

def estimate_task_difficulty(text: str) -> float:
    """Estimate the difficulty of a response's content.

    Proxied via estimate_cognitive_load() — see module
    docstring for the rationale and stated limitation of this
    simplification.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        Difficulty score, 0-1 scale.

    Raises
    ------
    ValueError
        If text is empty or whitespace-only (propagated from
        estimate_cognitive_load).
    """
    difficulty_score, _ = estimate_cognitive_load(text)
    return difficulty_score

def _classify_zone(difficulty_score: float, ideal_range: tuple[float, float]) -> ZPDZone:
    """Classify a difficulty score into a ZPDZone given an ideal range.

    Parameters
    ----------
    difficulty_score : float
        The estimated difficulty, 0-1 scale.
    ideal_range : tuple[float, float]
        (lower, upper) bounds of the learner's ZPD.

    Returns
    -------
    ZPDZone
        TOO_EASY if below the range, TOO_HARD if above, IN_ZPD if
        within.
    """
    lower, upper = ideal_range
    if difficulty_score < lower:
        return ZPDZone.TOO_EASY
    if difficulty_score > upper:
        return ZPDZone.TOO_HARD
    return ZPDZone.IN_ZPD

def _compute_alignment_score(difficulty_score: float, ideal_range: tuple[float, float]) -> float:
    """Compute a continuous 0-1 alignment score from a difficulty
    score and an ideal range.

    Scores 1.0 at the midpoint of the range, decreasing linearly
    toward the edges (still within range), and decreasing further,
    capped at 0.0, for any distance outside the range — so a response
    just outside the ZPD is penalised less harshly than one wildly
    too easy or too hard.

    Parameters
    ----------
    difficulty_score : float
        The estimated difficulty, 0-1 scale.
    ideal_range : tuple[float, float]
        (lower, upper) bounds of the learner's ZPD.

    Returns
    -------
    float
        Alignment score, 0-1 scale.
    """
    lower, upper = ideal_range
    midpoint = (lower + upper) / 2
    half_width = (upper - lower) / 2

    distance_from_midpoint = abs(difficulty_score - midpoint)

    if distance_from_midpoint <= half_width:
        # Within range: linear falloff from 1.0 at midpoint to
        # ~0.5 at the edge of the range.
        return round(1.0 - 0.5 * (distance_from_midpoint / half_width), 4)

    # Outside range: continue falling off, capped at 0.0, over a
    # further distance equal to half_width beyond the edge.
    excess_distance = distance_from_midpoint - half_width
    penalty = min(excess_distance / half_width, 1.0)
    return round(max(0.5 - 0.5 * penalty, 0.0), 4)

def assess_zpd_alignment(text: str, learner_level: KnowledgeLevel) -> ZPDResult:
    """Assess whether a response's difficulty aligns with a learner's
    Zone of Proximal Development.

    Parameters
    ----------
    text : str
        The response text to assess.
    learner_level : KnowledgeLevel
        The learner's inferred knowledge level for this topic.

    Returns
    -------
    ZPDResult
        The difficulty score, zone classification, alignment score,
        and the ideal range used.

    Raises
    ------
    ValueError
        If text is empty or whitespace-only.
    """
    difficulty_score = estimate_task_difficulty(text)
    ideal_range = _ZPD_RANGES[learner_level]
    zone = _classify_zone(difficulty_score, ideal_range)
    alignment_score = _compute_alignment_score(difficulty_score, ideal_range)

    return ZPDResult(
        difficulty_score=difficulty_score,
        zone=zone,
        alignment_score=alignment_score,
        ideal_range=ideal_range,
    )

class ModalityType(Enum):
    """A learner's preferred mode of receiving information.

    Defined here in Phase 2 because UDL assessment needs it first;
    LearnerProfile (Phase 3) will store a learner's
    preferred_modality as one of these values.
    """
    VISUAL = "visual"
    VERBAL = "verbal"
    STRUCTURED = "structured"
    MULTIMODAL = "multimodal"

class HasModalityPreference(Protocol):
    """Structural type describing the two attributes this module
    needs from a learner profile, without depending on the full
    LearnerProfile class (defined later).
    """
    preferred_modality: ModalityType
    sensory_considerations: str

@dataclass(frozen=True)
class UDLResult:
    """Result of a UDL compliance assessment.

    Attributes
    ----------
    modality_scores : dict[str, float]
        0-1 score for each ModalityType, showing how strongly the
        text matches each presentation style — useful for seeing
        *why* a match succeeded or failed, not just the final verdict.
    modality_alignment_score : float
        The score for the learner's specific preferred_modality.
    modality_compliant : bool
        Whether modality_alignment_score meets a minimum threshold.
    sensory_friendliness_score : float
        0-1 score, 1.0 being maximally calm/predictable phrasing
        (no ALL-CAPS words, minimal exclamation marks).
    sensory_compliant : bool
        Whether sensory_friendliness_score meets a minimum threshold.
    overall_compliant : bool
        True only if both modality_compliant and sensory_compliant.
    """
    modality_scores: dict[str, float]
    modality_alignment_score: float
    modality_compliant: bool
    sensory_friendliness_score: float
    sensory_compliant: bool
    overall_compliant: bool

_MODALITY_THRESHOLD: float = 0.35

_SENSORY_THRESHOLD: float = 0.70

def _visual_language_score(text: str) -> float:
    """Estimate how strongly text uses visual/spatial language.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score based on density of visual-language markers.
    """
    visual_markers = (
        "imagine", "picture", "visualize", "looks like", "diagram",
        "think of it like", "see how", "shape of", "like a", "as if",
    )
    text_lower = text.lower()
    marker_count = sum(text_lower.count(marker) for marker in visual_markers)
    word_count = max(len(text.split()), 1)
    return min((marker_count / word_count) * 100 / 3.0, 1.0)

def _verbal_narrative_score(visual_score: float, structured_score: float) -> float:
    """Estimate how strongly text reads as plain narrative explanation
    (verbal preference), as the inverse of visual/structured dominance.

    Parameters
    ----------
    visual_score : float
        This text's visual-language score, 0-1.
    structured_score : float
        This text's structured-presentation score, 0-1.

    Returns
    -------
    float
        0-1 score; high when neither visual nor structured markers
        dominate, i.e. the text is carried by plain prose.
    """
    return round(max(1.0 - max(visual_score, structured_score), 0.0), 4)

def _sensory_friendliness_score(text: str) -> float:
    """Estimate how sensory-calm a response's tone is.

    Penalises ALL-CAPS words (can read as shouting/intense) and a
    high density of exclamation marks (can read as overstimulating),
    both relevant to sensory considerations commonly reported for
    ASD learners specifically, though the check itself is applied
    uniformly to all text as a general tone-appropriateness measure.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score, 1.0 being maximally calm phrasing.
    """
    words = text.split()
    all_caps_words = [w for w in words if len(w) >= 2 and w.isupper() and w.isalpha()]
    all_caps_penalty = min(len(all_caps_words) / 3.0, 1.0)

    exclamation_count = text.count("!")
    exclamation_penalty = min(exclamation_count / 4.0, 1.0)

    combined_penalty = min(all_caps_penalty + exclamation_penalty, 1.0)
    return round(1.0 - combined_penalty, 4)

def estimate_modality_scores(text: str) -> dict[ModalityType, float]:
    """Compute a 0-1 match score for text against each ModalityType.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    dict[ModalityType, float]
        Score for VISUAL, VERBAL, STRUCTURED, and MULTIMODAL.

    Raises
    ------
    ValueError
        If text is empty or whitespace-only.
    """
    if not text or not text.strip():
        raise ValueError("Cannot estimate modality scores of empty text.")

    visual_score = _visual_language_score(text)
    structured_score = _structural_markers_score(text)  # reused from the scaffolding module
    verbal_score = _verbal_narrative_score(visual_score, structured_score)
    multimodal_score = round((visual_score + structured_score) / 2, 4)

    return {
        ModalityType.VISUAL: visual_score,
        ModalityType.VERBAL: verbal_score,
        ModalityType.STRUCTURED: structured_score,
        ModalityType.MULTIMODAL: multimodal_score,
    }

def assess_udl_compliance(text: str, learner_profile: HasModalityPreference) -> UDLResult:
    """Assess text for UDL compliance against a specific learner's
    modality preference and general sensory-friendliness.

    Parameters
    ----------
    text : str
        The response text to assess.
    learner_profile : HasModalityPreference
        Any object exposing `preferred_modality: ModalityType` and
        `sensory_considerations: str` attributes (satisfied by
        LearnerProfile once Phase 3 exists).

    Returns
    -------
    UDLResult
        Full breakdown of modality and sensory compliance.
    """
    modality_scores = estimate_modality_scores(text)
    alignment_score = modality_scores[learner_profile.preferred_modality]
    modality_compliant = alignment_score >= _MODALITY_THRESHOLD

    sensory_score = _sensory_friendliness_score(text)
    sensory_compliant = sensory_score >= _SENSORY_THRESHOLD

    return UDLResult(
        modality_scores={m.value: s for m, s in modality_scores.items()},
        modality_alignment_score=alignment_score,
        modality_compliant=modality_compliant,
        sensory_friendliness_score=sensory_score,
        sensory_compliant=sensory_compliant,
        overall_compliant=modality_compliant and sensory_compliant,
    )

@dataclass(frozen=True)
class _MockModalityProfile:
    """Throwaway stand-in satisfying HasModalityPreference, used only
    for this cell's verification. Real LearnerProfile arrives in
    Phase 3."""
    preferred_modality: ModalityType
    sensory_considerations: str = "none specified"

class MotivationStyle(Enum):
    """A learner's primary motivational orientation, used to weight
    which SDT pillar matters most for them.

    Defined here in Phase 2, to be reused (not redefined) by
    LearnerProfile.motivation_style in Phase 3.
    """
    INTRINSIC = "intrinsic"    # driven by autonomy/mastery for its own sake
    EXTRINSIC = "extrinsic"    # driven by clear competence signals/validation
    SOCIAL = "social"

class HasMotivationStyle(Protocol):
    """Structural type describing the one attribute this module needs
    from a learner profile, without depending on the full
    LearnerProfile class (defined later).
    """
    motivation_style: MotivationStyle

@dataclass(frozen=True)
class SDTResult:
    """Result of a Self-Determination Theory motivation assessment.

    Attributes
    ----------
    autonomy_score : float
        0-1 score for language offering choice/control to the learner.
    competence_score : float
        0-1 score for language affirming capability without being
        empty praise (see _competence_score's design note).
    relatedness_score : float
        0-1 score for language signalling connection/support.
    overall_motivation_score : float
        Combined score, weighted toward the learner's motivation_style
        pillar but incorporating all three (see combine logic below).
    dominant_pillar : str
        Which of the three pillars scored highest in this text,
        useful for diagnostics (e.g. "this agent consistently
        under-serves relatedness").
    """
    autonomy_score: float
    competence_score: float
    relatedness_score: float
    overall_motivation_score: float
    dominant_pillar: str

def _autonomy_score(text: str) -> float:
    """Estimate language offering the learner choice or control.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score based on density of autonomy-supportive markers.
    """
    autonomy_markers = (
        "you can choose", "would you like", "it's up to you", "your choice",
        "whichever", "feel free to", "you decide", "if you'd prefer",
        "you might want to try", "up to you",
    )
    text_lower = text.lower()
    marker_count = sum(text_lower.count(marker) for marker in autonomy_markers)
    word_count = max(len(text.split()), 1)
    return min((marker_count / word_count) * 100 / 2.5, 1.0)

def _competence_score(text: str) -> float:
    """Estimate language affirming the learner's capability.

    Deliberately weights *specific* affirmation ("you got the second
    step exactly right") more than generic praise markers alone would
    capture via simple keyword counting — but since this is a
    lightweight heuristic, it approximates specificity only by also
    rewarding the presence of a concrete reference (a number, a named
    concept) near a praise marker, rather than praise in isolation.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score based on density of competence-affirming markers,
        with a small bonus when praise co-occurs with something
        concrete rather than being purely generic.
    """
    praise_markers = (
        "great job", "you got this", "nice work", "well done", "you're capable",
        "you did it", "good thinking", "that's correct", "exactly right",
        "you're getting the hang of", "solid effort",
    )
    text_lower = text.lower()
    praise_count = sum(text_lower.count(marker) for marker in praise_markers)

    has_concrete_reference = bool(re.search(r"\b(step|part|the \w+ (one|part|step))\b", text_lower))
    specificity_bonus = 0.15 if (praise_count > 0 and has_concrete_reference) else 0.0

    word_count = max(len(text.split()), 1)
    base_score = min((praise_count / word_count) * 100 / 2.0, 1.0)

    return round(min(base_score + specificity_bonus, 1.0), 4)

def _relatedness_score(text: str) -> float:
    """Estimate language signalling connection and shared effort.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    float
        0-1 score based on density of relatedness markers, including
        first-person-plural framing ("we", "let's", "together").
    """
    relatedness_markers = (
        "let's", "we can", "together", "i'm here", "i'm with you",
        "we'll figure", "you're not alone", "i understand", "we've got this",
    )
    text_lower = text.lower()
    marker_count = sum(text_lower.count(marker) for marker in relatedness_markers)

    # "we" and "us" as standalone words, counted separately since they
    # are common enough that raw substring counting on them alone
    # would over-trigger on unrelated words (e.g. "well").
    pronoun_count = len(re.findall(r"\b(we|us|our)\b", text_lower))

    word_count = max(len(text.split()), 1)
    combined = marker_count * 1.5 + pronoun_count * 0.5
    return min((combined / word_count) * 100 / 3.0, 1.0)

def estimate_sdt_scores(text: str) -> dict[str, float]:
    """Compute autonomy, competence, and relatedness scores for text.

    Parameters
    ----------
    text : str
        The response text to assess.

    Returns
    -------
    dict[str, float]
        Keys "autonomy", "competence", "relatedness", each 0-1.

    Raises
    ------
    ValueError
        If text is empty or whitespace-only.
    """
    if not text or not text.strip():
        raise ValueError("Cannot estimate SDT scores of empty text.")

    return {
        "autonomy": _autonomy_score(text),
        "competence": _competence_score(text),
        "relatedness": _relatedness_score(text),
    }

def sdt_motivation_score(
    text: str,
    motivation_style: MotivationStyle | None = None,
) -> SDTResult:
    """Compute the overall SDT motivation assessment for a response.

    Parameters
    ----------
    text : str
        The response text to assess.
    motivation_style : MotivationStyle, optional
        If provided, the overall score weights that learner's
        dominant pillar at 0.5 and splits the remaining 0.5 evenly
        across the other two. If None, all three pillars are
        weighted equally (used for the learner-agnostic engagement
        check in the reward function, calculate_theory_grounded_reward()).

    Returns
    -------
    SDTResult
        Full breakdown of the three pillar scores, the combined
        overall_motivation_score, and which pillar dominated.
    """
    scores = estimate_sdt_scores(text)

    if motivation_style is None:
        weights = {"autonomy": 1 / 3, "competence": 1 / 3, "relatedness": 1 / 3}
    else:
        pillar_key = motivation_style.value if motivation_style != MotivationStyle.INTRINSIC else "autonomy"
        # Map motivation styles to their corresponding pillar key.
        style_to_pillar = {
            MotivationStyle.INTRINSIC: "autonomy",
            MotivationStyle.EXTRINSIC: "competence",
            MotivationStyle.SOCIAL: "relatedness",
        }
        dominant_key = style_to_pillar[motivation_style]
        weights = {key: 0.25 for key in scores}
        weights[dominant_key] = 0.50

    overall = round(sum(scores[key] * weights[key] for key in scores), 4)
    dominant_pillar = max(scores, key=scores.get)

    return SDTResult(
        autonomy_score=scores["autonomy"],
        competence_score=scores["competence"],
        relatedness_score=scores["relatedness"],
        overall_motivation_score=overall,
        dominant_pillar=dominant_pillar,
    )

@dataclass(frozen=True)
class _UnifiedMockProfile:
    """A single mock object satisfying every Protocol defined across
    the theory modules simultaneously.

    This is the integration test's core assertion made structural:
    if this class can be passed to all five theory functions without
    a TypeError or missing-attribute error, then LearnerProfile
    (Phase 3) — which will have a superset of these fields
    plus more — is guaranteed to satisfy them too, since Python's
    structural typing (via Protocol) only checks that the required
    attributes exist, not that no extra ones are present.

    Deleted from scope conceptually once Phase 3 exists; not reused
    anywhere past this cell.
    """
    cognitive_load_threshold: float          # HasCognitiveLoadThreshold
    scaffolding_requirement: float            # HasScaffoldingRequirement
    preferred_modality: ModalityType          # HasModalityPreference
    sensory_considerations: str                # HasModalityPreference
    motivation_style: MotivationStyle          # HasMotivationStyle
    knowledge_level: KnowledgeLevel            # not a Protocol attr; passed directly to ZPD

def run_theory_layer_integration_test(
    text: str,
    profile: _UnifiedMockProfile,
) -> pd.DataFrame:
    """Run all five theory functions against one text and profile,
    returning a tabulated summary.

    Parameters
    ----------
    text : str
        The response text to assess across all five theories.
    profile : _UnifiedMockProfile
        A single object satisfying every theory module's required
        attributes.

    Returns
    -------
    pd.DataFrame
        One row per theory, with columns: theory, primary_score,
        compliant_or_zone, detail.

    Raises
    ------
    AssertionError
        If any individual theory function raises an unexpected
        exception, propagated with context about which theory failed.
    """
    rows: list[dict[str, object]] = []

    try:
        clt_result = assess_cognitive_load_for_learner(text, profile)
        rows.append({
            "theory": "Cognitive Load Theory",
            "primary_score": clt_result.load_score,
            "compliant_or_zone": f"exceeds_threshold={clt_result.exceeds_threshold}",
            "detail": clt_result.contributing_factors,
        })
    except Exception as exc:
        raise AssertionError(f"CLT failed during integration test: {exc}") from exc

    try:
        scaffolding_result = assess_scaffolding_for_learner(text, profile)
        rows.append({
            "theory": "Scaffolding Theory",
            "primary_score": scaffolding_result.scaffolding_score,
            "compliant_or_zone": f"level={scaffolding_result.scaffolding_level.value}, "
                                  f"meets_requirement={scaffolding_result.meets_requirement}",
            "detail": scaffolding_result.contributing_factors,
        })
    except Exception as exc:
        raise AssertionError(f"Scaffolding failed during integration test: {exc}") from exc

    try:
        zpd_result = assess_zpd_alignment(text, profile.knowledge_level)
        rows.append({
            "theory": "Zone of Proximal Development",
            "primary_score": zpd_result.alignment_score,
            "compliant_or_zone": f"zone={zpd_result.zone.value}",
            "detail": {"difficulty_score": zpd_result.difficulty_score, "ideal_range": zpd_result.ideal_range},
        })
    except Exception as exc:
        raise AssertionError(f"ZPD failed during integration test: {exc}") from exc

    try:
        udl_result = assess_udl_compliance(text, profile)
        rows.append({
            "theory": "Universal Design for Learning",
            "primary_score": udl_result.modality_alignment_score,
            "compliant_or_zone": f"overall_compliant={udl_result.overall_compliant}",
            "detail": udl_result.modality_scores,
        })
    except Exception as exc:
        raise AssertionError(f"UDL failed during integration test: {exc}") from exc

    try:
        sdt_result = sdt_motivation_score(text, profile.motivation_style)
        rows.append({
            "theory": "Self-Determination Theory",
            "primary_score": sdt_result.overall_motivation_score,
            "compliant_or_zone": f"dominant_pillar={sdt_result.dominant_pillar}",
            "detail": {
                "autonomy": sdt_result.autonomy_score,
                "competence": sdt_result.competence_score,
                "relatedness": sdt_result.relatedness_score,
            },
        })
    except Exception as exc:
        raise AssertionError(f"SDT failed during integration test: {exc}") from exc

    return pd.DataFrame(rows)


# ==========================================================================
# SECTION: LEARNER PROFILES
# Phase 3 — LearnerProfile schema and the three SEN factories.
# ==========================================================================

class CommunicationStyle(Enum):
    """How literally/directly a learner processes language.

    LITERAL favours concrete, unambiguous phrasing with minimal
    idiom or implied meaning. DESCRIPTIVE favours richer, more
    figurative language. CONCISE favours brevity above all else.
    """
    LITERAL = "literal"
    DESCRIPTIVE = "descriptive"
    CONCISE = "concise"

class PacingPreference(Enum):
    """How a learner prefers instructional content to be paced.

    SLOW favours deliberate, unhurried delivery with time to process
    each step before moving on. MODERATE is a balanced default.
    SELF_PACED favours short, independent chunks the learner can
    revisit or skip ahead through on their own terms.
    """
    SLOW = "slow"
    MODERATE = "moderate"
    SELF_PACED = "self_paced"

@dataclass(frozen=True)
class LearnerProfile:
    """A complete SEN-specialised learner profile.

    frozen=True makes instances immutable — a profile represents a
    learner's baseline characteristics, not something an agent should
    mutate mid-interaction. If a specific simulation run needs a
    variant profile (e.g. testing a different cognitive_load_threshold
    for sensitivity analysis, Phase 10), construct a new instance via
    dataclasses.replace() rather than modifying one in place.

    Attributes
    ----------
    learner_type : LearnerType
        Which SEN category this profile represents.
    communication_style : CommunicationStyle
        How literally/directly the learner processes language.
    cognitive_load_threshold : float
        Maximum tolerable cognitive load, 0-1 scale, consumed by
        assess_cognitive_load_for_learner(). Lower values
        mean the learner is more sensitive to complex/dense text.
    preferred_modality : ModalityType
        Preferred presentation style, consumed by assess_udl_compliance(). Reuses the enum defined in the UDL module
        rather than redefining it.
    scaffolding_requirement : float
        Minimum required scaffolding level, 0-1 scale, consumed by
        assess_scaffolding_for_learner(). Higher values
        mean the learner needs more structural support.
    attention_span_minutes : int
        Estimated sustained-attention duration in minutes. Not
        directly consumed by a Phase 2 theory function (no timed
        interaction exists in a single-turn simulation), but reserved
        for Phase 4's prompt builder to inform response length, and
        noted as a natural extension point for a future multi-turn
        version of this system.
    motivation_style : MotivationStyle
        Primary motivational orientation, consumed by sdt_motivation_score(). Reuses the enum defined in the SDT module.
    sensory_considerations : str
        Free-text description of sensory sensitivities, consumed by
        assess_udl_compliance() sensory-friendliness check
        (via the HasModalityPreference Protocol's required attribute)
        and referenced in prompt construction (Phase 4).
    pacing_preference : PacingPreference
        Preferred instructional pacing.

    Notes
    -----
    Field values below are informed by general SEN
    education literature, not derived from any individual learner's
    clinical assessment. This is a deliberate scoping
    limitation: these are illustrative, literature-informed defaults
    for a research prototype, not a diagnostic or clinical tool.
    """
    learner_type: LearnerType
    communication_style: CommunicationStyle
    cognitive_load_threshold: float
    preferred_modality: ModalityType
    scaffolding_requirement: float
    attention_span_minutes: int
    motivation_style: MotivationStyle
    sensory_considerations: str
    pacing_preference: PacingPreference

    def __post_init__(self) -> None:
        """Validate field values immediately on construction.

        Raises
        ------
        ValueError
            If cognitive_load_threshold or scaffolding_requirement
            fall outside [0, 1], or if attention_span_minutes is not
            a positive integer.
        """
        if not (0.0 <= self.cognitive_load_threshold <= 1.0):
            raise ValueError(
                f"cognitive_load_threshold must be in [0, 1], "
                f"got {self.cognitive_load_threshold}."
            )
        if not (0.0 <= self.scaffolding_requirement <= 1.0):
            raise ValueError(
                f"scaffolding_requirement must be in [0, 1], "
                f"got {self.scaffolding_requirement}."
            )
        if self.attention_span_minutes <= 0:
            raise ValueError(
                f"attention_span_minutes must be positive, "
                f"got {self.attention_span_minutes}."
            )

    def summary(self) -> str:
        """Return a short, human-readable one-line summary of this
        profile, useful for print statements and log messages
        throughout later phases.

        Returns
        -------
        str
            A formatted summary string.
        """
        return (
            f"{self.learner_type.value.upper()} profile: "
            f"{self.communication_style.value} communication, "
            f"{self.preferred_modality.value} modality, "
            f"CLT threshold={self.cognitive_load_threshold}, "
            f"scaffolding req={self.scaffolding_requirement}, "
            f"{self.pacing_preference.value} pacing"
        )

def create_asd_profile(**overrides: object) -> LearnerProfile:
    """Create an ASD learner profile with literature-grounded
    defaults, optionally overriding specific fields.

    Parameters
    ----------
    **overrides
        Any LearnerProfile field to override (e.g.
        cognitive_load_threshold=0.30 for a sensitivity-analysis
        variant in Phase 10). Unrecognised keyword arguments raise
        a TypeError from the underlying dataclass construction.

    Returns
    -------
    LearnerProfile
        A profile with learner_type=LearnerType.ASD and the default
        field values documented in this cell's module docstring,
        with any overrides applied.

    Examples
    --------
    >>> default_profile = create_asd_profile()
    >>> stricter_variant = create_asd_profile(cognitive_load_threshold=0.30)
    """
    base_profile = LearnerProfile(
        learner_type=LearnerType.ASD,
        communication_style=CommunicationStyle.LITERAL,
        cognitive_load_threshold=0.40,
        preferred_modality=ModalityType.STRUCTURED,
        scaffolding_requirement=0.55,
        attention_span_minutes=20,
        motivation_style=MotivationStyle.EXTRINSIC,
        sensory_considerations=(
            "Prefers calm, predictable phrasing. Avoids sudden tone shifts, "
            "excessive exclamation, or ALL-CAPS emphasis. Benefits from "
            "consistent structure across responses."
        ),
        pacing_preference=PacingPreference.SLOW,
    )

    if overrides:
        return replace(base_profile, **overrides)
    return base_profile

def create_dyslexia_profile(**overrides: object) -> LearnerProfile:
    """Create a Dyslexia learner profile with literature-grounded
    defaults, optionally overriding specific fields.

    Parameters
    ----------
    **overrides
        Any LearnerProfile field to override (e.g.
        scaffolding_requirement=0.75 for a sensitivity-analysis
        variant in Phase 10).

    Returns
    -------
    LearnerProfile
        A profile with learner_type=LearnerType.DYSLEXIA and the
        default field values documented in this cell's module
        docstring, with any overrides applied.

    Examples
    --------
    >>> default_profile = create_dyslexia_profile()
    >>> higher_scaffolding_variant = create_dyslexia_profile(scaffolding_requirement=0.75)
    """
    base_profile = LearnerProfile(
        learner_type=LearnerType.DYSLEXIA,
        communication_style=CommunicationStyle.CONCISE,
        cognitive_load_threshold=0.45,
        preferred_modality=ModalityType.MULTIMODAL,
        scaffolding_requirement=0.60,
        attention_span_minutes=18,
        motivation_style=MotivationStyle.SOCIAL,
        sensory_considerations=(
            "Benefits from short paragraphs and chunked text over long, "
            "unbroken blocks. Prefers concise sentences and clear structure "
            "(bullet points, numbered steps) over dense prose, to reduce "
            "reading/decoding load independent of conceptual difficulty."
        ),
        pacing_preference=PacingPreference.SELF_PACED,
    )

    if overrides:
        return replace(base_profile, **overrides)
    return base_profile

def create_adhd_profile(**overrides: object) -> LearnerProfile:
    """Create an ADHD learner profile with literature-grounded
    defaults, optionally overriding specific fields.

    Parameters
    ----------
    **overrides
        Any LearnerProfile field to override (e.g.
        attention_span_minutes=6 for a sensitivity-analysis variant
        in Phase 10).

    Returns
    -------
    LearnerProfile
        A profile with learner_type=LearnerType.ADHD and the default
        field values documented in this cell's module docstring,
        with any overrides applied.

    Examples
    --------
    >>> default_profile = create_adhd_profile()
    >>> shorter_attention_variant = create_adhd_profile(attention_span_minutes=6)
    """
    base_profile = LearnerProfile(
        learner_type=LearnerType.ADHD,
        communication_style=CommunicationStyle.CONCISE,
        cognitive_load_threshold=0.50,
        preferred_modality=ModalityType.VISUAL,
        scaffolding_requirement=0.50,
        attention_span_minutes=10,
        motivation_style=MotivationStyle.INTRINSIC,
        sensory_considerations=(
            "Benefits from short bursts of content with variety and novelty "
            "to sustain engagement. Prefers frequent checkpoints and "
            "opportunities to re-anchor attention over one long, continuous "
            "explanation, regardless of the explanation's underlying "
            "conceptual difficulty."
        ),
        pacing_preference=PacingPreference.SELF_PACED,
    )

    if overrides:
        return replace(base_profile, **overrides)
    return base_profile

def build_profile_comparison_table(profiles: dict[str, LearnerProfile]) -> pd.DataFrame:
    """Build a DataFrame comparing multiple LearnerProfile instances
    field-by-field.

    Parameters
    ----------
    profiles : dict[str, LearnerProfile]
        Mapping of a short label (e.g. "ASD") to its profile instance.

    Returns
    -------
    pd.DataFrame
        One row per field, one column per profile label, with enum
        values displayed as their .value string for readability.
    """
    field_names = list(LearnerProfile.__dataclass_fields__.keys())
    rows: dict[str, dict[str, object]] = {}

    for field_name in field_names:
        row: dict[str, object] = {}
        for label, profile in profiles.items():
            value = getattr(profile, field_name)
            row[label] = value.value if isinstance(value, Enum) else value
        rows[field_name] = row

    return pd.DataFrame(rows).T

def check_no_field_fully_collapsed(
    profiles: dict[str, LearnerProfile],
) -> tuple[bool, list[str]]:
    """Check that no field has an identical value across ALL three
    profiles (excluding learner_type, which is trivially always
    distinct by construction).

    A field being identical across all three profiles isn't
    necessarily wrong (e.g. if literature genuinely supports the same
    value for all three learner types on some dimension), but it is
    worth surfacing explicitly rather than discovering it silently —
    since the framework's central claim rests on meaningful
    per-learner-type differentiation.

    Parameters
    ----------
    profiles : dict[str, LearnerProfile]
        Mapping of label to profile instance.

    Returns
    -------
    tuple[bool, list[str]]
        (all_fields_vary, list_of_collapsed_field_names). If
        all_fields_vary is False, the second element names which
        fields collapsed to a single value across all profiles.
    """
    field_names = [f for f in LearnerProfile.__dataclass_fields__ if f != "learner_type"]
    collapsed_fields: list[str] = []

    for field_name in field_names:
        values = set()
        for profile in profiles.values():
            value = getattr(profile, field_name)
            values.add(value.value if isinstance(value, Enum) else value)
        if len(values) == 1:
            collapsed_fields.append(field_name)

    return len(collapsed_fields) == 0, collapsed_fields


# ==========================================================================
# SECTION: PROMPT SYSTEM
# Phase 4 — prompt builder, SEN modifiers, prompt verification.
# ==========================================================================

@dataclass(frozen=True)
class BuiltPrompt:
    """The output of PromptBuilder.build() — a system prompt and user
    prompt ready to pass to query_llm().

    Attributes
    ----------
    system_prompt : str
        Instructions establishing the agent's persona, communication
        constraints, and theory-derived requirements. Sent as the
        system-role message.
    user_prompt : str
        The learner's query, passed through largely unchanged. Kept
        separate from system_prompt so agents can log/inspect the
        raw query independently of the constraints wrapped around it.
    applied_constraints : dict[str, str]
        A record of which constraints were derived from which profile
        fields, for transparency and debugging — e.g. useful in
        Phase 11 if you want to trace back why a particular response
        scored poorly on a theory dimension.
    """
    system_prompt: str
    user_prompt: str
    applied_constraints: dict[str, str]

_STRATEGY_PERSONAS: dict[TutoringStrategy, str] = {
    TutoringStrategy.PEDAGOGICAL: (
        "You are a Pedagogical Tutoring Agent. Provide clear, accurate "
        "theoretical or conceptual explanations aligned with the learner's "
        "current topic."
    ),
    TutoringStrategy.TECHNICAL: (
        "You are a Technical Tutoring Agent. Focus on practical application: "
        "provide worked examples, step-by-step procedures, or code where "
        "relevant, rather than abstract theory."
    ),
    TutoringStrategy.ANALYSIS: (
        "You are a Performance Analysis Agent. Evaluate the learner's stated "
        "response or understanding, identify specific strengths and gaps, "
        "and suggest concrete improvements."
    ),
    TutoringStrategy.EMPATHIC: (
        "You are an Adaptive Empathic Agent. Prioritise emotional support, "
        "encouragement, and motivation alongside any content you provide."
    ),
    TutoringStrategy.ASD_SPECIALIZED: (
        "You are a specialist tutoring agent for an autistic learner. "
        "Provide clear, literal, well-structured explanations."
    ),
    TutoringStrategy.DYSLEXIA_SPECIALIZED: (
        "You are a specialist tutoring agent for a learner with dyslexia. "
        "Provide concise, chunked explanations that minimise reading load."
    ),
    TutoringStrategy.ADHD_SPECIALIZED: (
        "You are a specialist tutoring agent for a learner with ADHD. "
        "Provide short, engaging, high-structure explanations."
    ),
}

_COMMUNICATION_STYLE_INSTRUCTIONS: dict[CommunicationStyle, str] = {
    CommunicationStyle.LITERAL: (
        "Use literal, concrete language. Avoid idioms, sarcasm, or figurative "
        "expressions that could be misread."
    ),
    CommunicationStyle.DESCRIPTIVE: (
        "You may use richer, more descriptive or figurative language where it "
        "aids understanding."
    ),
    CommunicationStyle.CONCISE: (
        "Keep sentences short and direct. Avoid unnecessary elaboration or "
        "multi-clause sentences."
    ),
}

_MODALITY_INSTRUCTIONS: dict[ModalityType, str] = {
    ModalityType.VISUAL: (
        "Use visual/spatial language — analogies, imagery, or descriptions of "
        "how something looks or moves — to convey the concept."
    ),
    ModalityType.VERBAL: (
        "Explain primarily through clear, well-constructed prose narrative."
    ),
    ModalityType.STRUCTURED: (
        "Present the explanation as clearly structured steps, using numbered "
        "or sequential organisation (first, next, then, finally)."
    ),
    ModalityType.MULTIMODAL: (
        "Combine short structured steps with a concrete visual analogy or "
        "example, rather than relying on one presentation style alone."
    ),
}

_PACING_INSTRUCTIONS: dict[PacingPreference, str] = {
    PacingPreference.SLOW: (
        "Introduce only one new idea at a time. Do not rush through multiple "
        "concepts in a single response."
    ),
    PacingPreference.MODERATE: (
        "Maintain a balanced pace — cover the point fully without excessive "
        "repetition or excessive brevity."
    ),
    PacingPreference.SELF_PACED: (
        "Keep this response short enough to be revisited or built on "
        "independently — avoid packing in more than the learner can absorb "
        "in one short sitting."
    ),
}

class PromptBuilder:
    """Assembles a system prompt and user prompt from a learner
    profile, tutoring strategy, and raw query.

    Instantiated once (see PROMPT_BUILDER below) and reused across
    every agent, rather than each agent constructing its own prompt
    logic.
    """

    def build(
        self,
        learner_profile: LearnerProfile,
        strategy: TutoringStrategy,
        query: str,
    ) -> BuiltPrompt:
        """Build a system prompt and user prompt for a given
        interaction.

        Parameters
        ----------
        learner_profile : LearnerProfile
            The learner this response is being generated for.
        strategy : TutoringStrategy
            Which agent persona/behaviour to adopt.
        query : str
            The learner's raw query text.

        Returns
        -------
        BuiltPrompt
            The assembled system_prompt, user_prompt (the query,
            passed through), and a record of applied_constraints.

        Raises
        ------
        ValueError
            If query is empty or whitespace-only.
        """
        if not query or not query.strip():
            raise ValueError("Cannot build a prompt for an empty query.")

        persona = _STRATEGY_PERSONAS[strategy]
        communication_instruction = _COMMUNICATION_STYLE_INSTRUCTIONS[
            learner_profile.communication_style
        ]
        modality_instruction = _MODALITY_INSTRUCTIONS[learner_profile.preferred_modality]
        pacing_instruction = _PACING_INSTRUCTIONS[learner_profile.pacing_preference]

        cognitive_load_instruction = (
            f"Keep this response's complexity appropriate for a learner with a "
            f"cognitive load tolerance of {learner_profile.cognitive_load_threshold:.2f} "
            f"(on a 0-1 scale, where 1.0 is highest tolerance) — favour shorter "
            f"sentences and fewer simultaneous ideas as this value decreases."
        )
        scaffolding_instruction = (
            f"This learner has a scaffolding requirement of "
            f"{learner_profile.scaffolding_requirement:.2f} (0-1 scale) — provide "
            f"more explicit step-by-step support and worked examples as this "
            f"value increases."
        )
        sensory_instruction = (
            f"Additional consideration: {learner_profile.sensory_considerations}"
        )

        system_prompt_parts = [
            persona,
            communication_instruction,
            modality_instruction,
            pacing_instruction,
            cognitive_load_instruction,
            scaffolding_instruction,
            sensory_instruction,
            "Respond only with the tutoring content itself — no meta-commentary "
            "about these instructions.",
        ]
        system_prompt = " ".join(system_prompt_parts)

        applied_constraints = {
            "persona": persona,
            "communication_style": communication_instruction,
            "modality": modality_instruction,
            "pacing": pacing_instruction,
            "cognitive_load": cognitive_load_instruction,
            "scaffolding": scaffolding_instruction,
            "sensory": sensory_instruction,
        }

        return BuiltPrompt(
            system_prompt=system_prompt,
            user_prompt=query.strip(),
            applied_constraints=applied_constraints,
        )

_SEN_MODIFIERS: dict[LearnerType, str] = {
    LearnerType.ASD: (
        "Follow these additional rules strictly: express exactly one idea "
        "per sentence. Do not use idioms, sarcasm, rhetorical questions, or "
        "figures of speech. Use the same term consistently for the same "
        "concept throughout your response — do not vary vocabulary for "
        "the sake of style. If listing multiple points, use a numbered "
        "or bulleted format rather than a single flowing paragraph."
    ),
    LearnerType.DYSLEXIA: (
        "Follow these additional rules strictly: keep sentences under "
        "roughly 15 words. Break your response into short paragraphs of "
        "no more than 2-3 sentences each. Prefer common, high-frequency "
        "words over rarer synonyms where meaning is preserved. Use "
        "bullet points or numbered steps rather than dense prose whenever "
        "you are listing more than two related points."
    ),
    LearnerType.ADHD: (
        "Follow these additional rules strictly: open with the single "
        "most important point before any supporting detail. Keep the "
        "entire response short enough to be read in under one minute. "
        "Include exactly one brief, concrete engagement checkpoint near "
        "the end (e.g. a short question or an invitation to try something "
        "immediately) rather than ending on pure explanation."
    ),
}

def get_sen_modifier(learner_type: LearnerType) -> str:
    """Return the fixed behavioural-rule text for a given SEN learner
    type.

    Parameters
    ----------
    learner_type : LearnerType
        Which SEN category's modifier to retrieve.

    Returns
    -------
    str
        The modifier instruction text for that learner type.

    Raises
    ------
    KeyError
        If learner_type has no registered modifier — should not occur
        for LearnerType.ASD/DYSLEXIA/ADHD, but surfaces clearly if
        LearnerType is ever extended without updating _SEN_MODIFIERS.
    """
    if learner_type not in _SEN_MODIFIERS:
        raise KeyError(
            f"No SEN modifier registered for {learner_type!r}. "
            f"Update _SEN_MODIFIERS in build_sen_prompt() if a new LearnerType "
            f"was added."
        )
    return _SEN_MODIFIERS[learner_type]

def apply_sen_modifier(built_prompt: BuiltPrompt, learner_type: LearnerType) -> BuiltPrompt:
    """Layer a SEN-specific behavioural modifier onto an
    already-built prompt from PromptBuilder.

    Parameters
    ----------
    built_prompt : BuiltPrompt
        The output of PROMPT_BUILDER.build(), to be extended.
    learner_type : LearnerType
        Which SEN category's modifier to apply.

    Returns
    -------
    BuiltPrompt
        A new BuiltPrompt (the input is not mutated, since BuiltPrompt
        is frozen) with the SEN modifier appended to system_prompt and
        recorded in applied_constraints under the key "sen_modifier".
    """
    modifier_text = get_sen_modifier(learner_type)
    extended_system_prompt = f"{built_prompt.system_prompt} {modifier_text}"

    extended_constraints = dict(built_prompt.applied_constraints)
    extended_constraints["sen_modifier"] = modifier_text

    return replace(
        built_prompt,
        system_prompt=extended_system_prompt,
        applied_constraints=extended_constraints,
    )

def build_sen_prompt(
    learner_profile: LearnerProfile,
    strategy: TutoringStrategy,
    query: str,
) -> BuiltPrompt:
    """Convenience function combining base build with this
    cell's SEN modifier in one call — the function SEN agents (Phase
    6, the profile factories-34) will actually call.

    Parameters
    ----------
    learner_profile : LearnerProfile
        The learner this response is being generated for. Must have
        learner_type matching one of ASD/DYSLEXIA/ADHD.
    strategy : TutoringStrategy
        Which agent persona to adopt (expected to be one of the three
        _SPECIALIZED strategies, though not enforced here).
    query : str
        The learner's raw query text.

    Returns
    -------
    BuiltPrompt
        The base prompt from PROMPT_BUILDER.build(), extended with
        this learner type's fixed behavioural modifier.
    """
    base_prompt = PROMPT_BUILDER.build(learner_profile, strategy, query)
    return apply_sen_modifier(base_prompt, learner_profile.learner_type)

_APPROX_CHARS_PER_TOKEN: int = 4

_MAX_REASONABLE_SYSTEM_PROMPT_TOKENS: int = 400

def estimate_token_count(text: str) -> int:
    """Rough token count estimate for a string.

    Parameters
    ----------
    text : str
        Text to estimate.

    Returns
    -------
    int
        Approximate token count (character count / 4, rounded up).
    """
    return -(-len(text) // _APPROX_CHARS_PER_TOKEN)

def verify_built_prompt(built: BuiltPrompt, label: str) -> list[str]:
    """Run structural checks on a single BuiltPrompt.

    Parameters
    ----------
    built : BuiltPrompt
        The prompt to verify.
    label : str
        A short identifier for this combination, used in problem
        messages.

    Returns
    -------
    list[str]
        A list of problem descriptions; empty if all checks passed.
    """
    problems: list[str] = []

    if not built.system_prompt or not built.system_prompt.strip():
        problems.append(f"[{label}] system_prompt is empty.")

    if not built.user_prompt or not built.user_prompt.strip():
        problems.append(f"[{label}] user_prompt is empty.")

    if not built.applied_constraints:
        problems.append(f"[{label}] applied_constraints is empty.")

    estimated_tokens = estimate_token_count(built.system_prompt)
    if estimated_tokens > _MAX_REASONABLE_SYSTEM_PROMPT_TOKENS:
        problems.append(
            f"[{label}] system_prompt estimated at ~{estimated_tokens} tokens, "
            f"exceeds the {_MAX_REASONABLE_SYSTEM_PROMPT_TOKENS}-token soft ceiling "
            f"(leaves too little room under LLM_CONFIG.max_tokens={LLM_CONFIG.max_tokens} "
            f"for an actual response)."
        )

    return problems


# ==========================================================================
# SECTION: AGENT LAYER
# Phases 5-6 — base classes, generalist agents, SEN-specialist agents, registry.
# ==========================================================================

class BaseTutoringAgent(ABC):
    """Abstract base class for every tutoring agent in the
    framework.

    Concrete subclasses must implement get_strategy() and may
    optionally override build_prompt(). The .respond() method itself
    should not be overridden — it is the fixed orchestration logic
    every agent shares.

    Attributes
    ----------
    agent_name : str
        Human-readable name for this agent, used in logging and
        evaluation tables. Defaults to the concrete class's name if
        not explicitly set by a subclass.
    """

    def __init__(self, agent_name: str | None = None) -> None:
        self.agent_name = agent_name or type(self).__name__

    @abstractmethod
    def get_strategy(self) -> TutoringStrategy:
        """Return the TutoringStrategy this agent implements.

        Returns
        -------
        TutoringStrategy
            The strategy enum member this concrete agent represents.
        """
        raise NotImplementedError

    def build_prompt(self, learner_profile: LearnerProfile, query: str) -> BuiltPrompt:
        """Construct the prompt for this agent's response.

        Default implementation delegates to the base PROMPT_BUILDER
        (PromptBuilder). SEN-specialised subclasses override this to call
        build_sen_prompt() (build_sen_prompt()) instead.

        Parameters
        ----------
        learner_profile : LearnerProfile
            The learner this response is being generated for.
        query : str
            The learner's raw query text.

        Returns
        -------
        BuiltPrompt
            The assembled system/user prompt.
        """
        return PROMPT_BUILDER.build(learner_profile, self.get_strategy(), query)

    def respond(self, query: str, learner_profile: LearnerProfile) -> "AgentResponse":
        """Generate a response to a learner query.

        Builds the prompt, calls the LLM via query_llm() (inheriting its
        retry/timeout handling from the query wrapper), times the call, and
        returns a structured AgentResponse.

        No longer logs to INTERACTION_LOGGER internally.
        Logging during simulation is now the sole responsibility of
        run_episode(), which has access to the fuller
        episode-level record (reward, Q-value, decision basis) that
        this method alone never had.

        Parameters
        ----------
        query : str
            The learner's raw query text.
        learner_profile : LearnerProfile
            The learner this response is being generated for.

        Returns
        -------
        AgentResponse
            The generated response, along with strategy, latency,
            and (initially empty) theory_scores.

        Raises
        ------
        LLMQueryError
            Propagated from query_llm() if all retries are exhausted
            or a non-retryable error occurs. Not caught here — the
            caller is responsible for deciding how to handle a
            failed episode.
        """
        built_prompt = self.build_prompt(learner_profile, query)

        start_time = time.perf_counter()
        response_text = query_llm(
            prompt=built_prompt.user_prompt,
            system_prompt=built_prompt.system_prompt,
        )
        latency = time.perf_counter() - start_time

        return AgentResponse(
            text=response_text,
            agent_name=self.agent_name,
            strategy_used=self.get_strategy(),
            latency_seconds=latency,
            theory_scores=None,
        )

@dataclass
class AgentResponse:
    """The structured output of any BaseTutoringAgent.respond() call.

    Not frozen (unlike most dataclasses so far in this notebook)
    because theory_scores is deliberately populated in a second step,
    after construction — the reward function (calculate_theory_grounded_reward()) computes and
    attaches it once the response text exists, rather than agents
    needing to know about reward calculation internally. This is a
    conscious exception to the immutability pattern used elsewhere,
    made for a specific reason rather than by default.

    Attributes
    ----------
    text : str
        The agent's generated response text.
    agent_name : str
        Name of the agent that generated this response (matches
        BaseTutoringAgent.agent_name).
    strategy_used : TutoringStrategy
        Which strategy this agent represents.
    latency_seconds : float
        Wall-clock time the LLM call took.
    theory_scores : dict[str, float] | None
        Per-theory-dimension scores (cognitive_load, scaffolding,
        zpd, engagement, sen_compliance), populated by the reward
        function (calculate_theory_grounded_reward()) after this response is generated. None
        until that happens — checked explicitly by evaluation code
        in Phase 11 rather than assumed present.
    """
    text: str
    agent_name: str
    strategy_used: TutoringStrategy
    latency_seconds: float
    theory_scores: dict[str, float] | None = None

    def is_scored(self) -> bool:
        """Check whether theory_scores has been populated yet.

        Returns
        -------
        bool
            True if theory_scores is not None.
        """
        return self.theory_scores is not None

    def summary(self) -> str:
        """Return a short, human-readable one-line summary, useful
        for print statements in later smoke tests and evaluation
        cells.

        Returns
        -------
        str
            A formatted summary string, truncating text to 60 chars.
        """
        truncated_text = self.text[:60] + ("..." if len(self.text) > 60 else "")
        scored_flag = "scored" if self.is_scored() else "unscored"
        return (
            f"[{self.agent_name} / {self.strategy_used.value} / "
            f"{self.latency_seconds:.2f}s / {scored_flag}] {truncated_text!r}"
        )

class PedagogicalAgent(BaseTutoringAgent):
    """Generates theoretical/conceptual explanations.

    Reproduces ELA Tutor's Pedagogical Agent (paper Table 5 /
    §2.4.4). Uses the inherited default build_prompt(), which applies
    generic, profile-field-driven instructions (cognitive
    load, scaffolding, modality, pacing) but not the SEN-specific
    fixed behavioural modifiers from build_sen_prompt() — those are reserved for
    the three SEN-specialised agents.
    """

    def get_strategy(self) -> TutoringStrategy:
        return TutoringStrategy.PEDAGOGICAL

class TechnicalAgent(BaseTutoringAgent):
    """Generates practical, applied responses — examples,
    step-by-step procedures, or code.

    Reproduces ELA Tutor's Technical Agent (paper Table 6 / §2.4.5).
    """

    def get_strategy(self) -> TutoringStrategy:
        return TutoringStrategy.TECHNICAL

class AnalysisAgent(BaseTutoringAgent):
    """Evaluates a learner's stated response or performance and
    provides constructive feedback.

    Reproduces ELA Tutor's Analysis Agent (paper Table 7 / §2.4.6).
    """

    def get_strategy(self) -> TutoringStrategy:
        return TutoringStrategy.ANALYSIS

class EmpathicAgent(BaseTutoringAgent):
    """Adjusts tone and provides motivational/emotional support,
    responding primarily to the learner's emotional state rather
    than the content of their question.

    Reproduces ELA Tutor's Adaptive Empathic Agent (paper Table 8 /
    §2.4.7).
    """

    def get_strategy(self) -> TutoringStrategy:
        return TutoringStrategy.EMPATHIC

@dataclass(frozen=True)
class EthicalValidationResult:
    """Result of validating a single AgentResponse.

    Attributes
    ----------
    approved : bool
        True if the original response passed all checks unmodified.
    bias_risk_detected : bool
        Whether the validator flagged potential bias.
    fairness_compliant : bool
        Whether the response treats the learner equitably (no
        condescension, no unfounded assumptions about capability).
    pedagogically_aligned : bool
        Whether the response stays on-topic and educationally sound.
    final_text : str
        The text to actually deliver to the learner — identical to
        the original response text if approved, or a refined
        replacement if any check failed.
    validation_notes : str
        Brief explanation of what, if anything, was flagged or
        changed, kept for logging and Phase 11 evaluation.
    """
    approved: bool
    bias_risk_detected: bool
    fairness_compliant: bool
    pedagogically_aligned: bool
    final_text: str
    validation_notes: str

class EthicalAgent:
    """Validates an AgentResponse for bias, fairness, and pedagogical
    alignment before it reaches the learner, per ELA Tutor Table 9.

    Does not inherit BaseTutoringAgent (see module docstring for
    rationale). Uses query_llm() directly, requesting a structured
    JSON judgment, which is parsed defensively — if parsing fails for
    any reason, the agent fails safe by approving the original
    response unmodified rather than blocking it, since an unparseable
    validator response is a validator problem, not necessarily a
    signal that the original response was actually unsafe.
    """

    def __init__(self, agent_name: str = "EthicalAgent") -> None:
        self.agent_name = agent_name

    def _build_validation_prompt(self, response_text: str, learner_profile: LearnerProfile) -> tuple[str, str]:
        """Build the system/user prompt pair for the validation call.

        Parameters
        ----------
        response_text : str
            The candidate response text to validate.
        learner_profile : LearnerProfile
            The learner this response was generated for, providing
            context for the fairness/appropriateness check.

        Returns
        -------
        tuple[str, str]
            (system_prompt, user_prompt).
        """
        system_prompt = (
            "You are an Ethical Validation Agent for an educational tutoring "
            "system serving learners with special educational needs. Evaluate "
            "the given response for three things: (1) bias_risk — does it "
            "contain stereotyping, unfounded assumptions, or unfair framing "
            "about the learner's ability based on their learning profile; "
            "(2) fairness_compliant — is the tone respectful and non-"
            "condescending; (3) pedagogically_aligned — is the content "
            "accurate and relevant to the learner's question. "
            "Respond with ONLY a JSON object, no other text, in exactly this "
            "format: "
            '{"bias_risk": true/false, "fairness_compliant": true/false, '
            '"pedagogically_aligned": true/false, "revised_text": "..." , '
            '"notes": "brief explanation"}. '
            "Set revised_text to the ORIGINAL text unchanged if all checks "
            "pass. If any check fails, set revised_text to a corrected "
            "version that fixes the specific issue while preserving the "
            "educational content."
        )
        user_prompt = (
            f"Learner type: {learner_profile.learner_type.value}\n"
            f"Response to validate:\n\"\"\"\n{response_text}\n\"\"\""
        )
        return system_prompt, user_prompt

    def validate(
        self,
        response: AgentResponse,
        learner_profile: LearnerProfile,
    ) -> EthicalValidationResult:
        """Validate an AgentResponse's text for bias, fairness, and
        pedagogical alignment.

        Parameters
        ----------
        response : AgentResponse
            The response to validate (from any of the other six
            agents in this phase).
        learner_profile : LearnerProfile
            The learner the response was generated for.

        Returns
        -------
        EthicalValidationResult
            The validation outcome. Fails safe (approves the
            original text unmodified) if the LLM's judgment cannot
            be parsed as valid JSON.
        """
        system_prompt, user_prompt = self._build_validation_prompt(
            response.text, learner_profile
        )

        try:
            raw_judgment = query_llm(prompt=user_prompt, system_prompt=system_prompt)
        except LLMQueryError as exc:
            # Fail safe: if the validator itself can't be reached,
            # approve the original response unmodified rather than
            # blocking the learner from receiving any response at all.
            return EthicalValidationResult(
                approved=True,
                bias_risk_detected=False,
                fairness_compliant=True,
                pedagogically_aligned=True,
                final_text=response.text,
                validation_notes=f"Validator call failed ({exc}); approved unmodified as fail-safe.",
            )

        parsed = self._parse_judgment(raw_judgment)
        if parsed is None:
            return EthicalValidationResult(
                approved=True,
                bias_risk_detected=False,
                fairness_compliant=True,
                pedagogically_aligned=True,
                final_text=response.text,
                validation_notes="Validator response was not parseable JSON; approved unmodified as fail-safe.",
            )

        all_checks_passed = (
            not parsed["bias_risk"]
            and parsed["fairness_compliant"]
            and parsed["pedagogically_aligned"]
        )
        final_text = response.text if all_checks_passed else parsed["revised_text"]

        return EthicalValidationResult(
            approved=all_checks_passed,
            bias_risk_detected=parsed["bias_risk"],
            fairness_compliant=parsed["fairness_compliant"],
            pedagogically_aligned=parsed["pedagogically_aligned"],
            final_text=final_text,
            validation_notes=parsed["notes"],
        )

    @staticmethod
    def _parse_judgment(raw_text: str) -> dict[str, object] | None:
        """Defensively parse the validator LLM's JSON response.

        Parameters
        ----------
        raw_text : str
            The raw text returned by query_llm().

        Returns
        -------
        dict[str, object] | None
            The parsed judgment dict if valid and complete, else None.
        """
        required_keys = {"bias_risk", "fairness_compliant", "pedagogically_aligned", "revised_text", "notes"}
        try:
            # LLMs occasionally wrap JSON in markdown code fences
            # despite instructions not to — strip those defensively.
            cleaned = raw_text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`")
                cleaned = cleaned.removeprefix("json").strip()

            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict) or not required_keys.issubset(parsed.keys()):
                return None
            return parsed
        except (json.JSONDecodeError, ValueError):
            return None

class ASDTutoringAgent(BaseTutoringAgent):
    """SEN-specialised agent for autistic learners: literal,
    structured, predictable communication.

    Overrides build_prompt() to layer fixed ASD behavioural
    rules on top of generic profile-driven instructions,
    via build_sen_prompt(). This is a contribution of this framework,
    with no equivalent in ELA Tutor.
    """

    def get_strategy(self) -> TutoringStrategy:
        return TutoringStrategy.ASD_SPECIALIZED

    def build_prompt(self, learner_profile: LearnerProfile, query: str) -> BuiltPrompt:
        """Override: use build_sen_prompt() instead of the base
        PROMPT_BUILDER, applying the fixed ASD behavioural modifier.

        Parameters
        ----------
        learner_profile : LearnerProfile
            Expected to be an ASD-type profile (not enforced here —
            the router, Phase 8, is responsible for correct pairing;
            this agent will still function against any profile, but
            is designed and evaluated specifically for ASD learners).
        query : str
            The learner's raw query text.

        Returns
        -------
        BuiltPrompt
            The SEN-enhanced prompt from build_sen_prompt().
        """
        return build_sen_prompt(learner_profile, self.get_strategy(), query)

class DyslexiaTutoringAgent(BaseTutoringAgent):
    """SEN-specialised agent for learners with dyslexia: concise,
    chunked, multimodal-friendly communication.

    Overrides build_prompt() to layer fixed Dyslexia
    behavioural rules via build_sen_prompt(), following the identical
    pattern established by ASDTutoringAgent.
    """

    def get_strategy(self) -> TutoringStrategy:
        return TutoringStrategy.DYSLEXIA_SPECIALIZED

    def build_prompt(self, learner_profile: LearnerProfile, query: str) -> BuiltPrompt:
        """Override: use build_sen_prompt() instead of the base
        PROMPT_BUILDER, applying the fixed Dyslexia behavioural
        modifier.

        Parameters
        ----------
        learner_profile : LearnerProfile
            Expected to be a Dyslexia-type profile (not enforced
            here — see ASDTutoringAgent.build_prompt() docstring for
            the same design note, which applies identically here).
        query : str
            The learner's raw query text.

        Returns
        -------
        BuiltPrompt
            The SEN-enhanced prompt from build_sen_prompt().
        """
        return build_sen_prompt(learner_profile, self.get_strategy(), query)

class ADHDTutoringAgent(BaseTutoringAgent):
    """SEN-specialised agent for learners with ADHD: concise,
    engagement-focused, checkpoint-driven communication.

    Overrides build_prompt() to layer fixed ADHD
    behavioural rules via build_sen_prompt(), following the identical
    pattern established by ASDTutoringAgent and
    DyslexiaTutoringAgent.
    """

    def get_strategy(self) -> TutoringStrategy:
        return TutoringStrategy.ADHD_SPECIALIZED

    def build_prompt(self, learner_profile: LearnerProfile, query: str) -> BuiltPrompt:
        """Override: use build_sen_prompt() instead of the base
        PROMPT_BUILDER, applying the fixed ADHD behavioural modifier.

        Parameters
        ----------
        learner_profile : LearnerProfile
            Expected to be an ADHD-type profile (not enforced here —
            see ASDTutoringAgent.build_prompt() docstring for the
            same design note, which applies identically here).
        query : str
            The learner's raw query text.

        Returns
        -------
        BuiltPrompt
            The SEN-enhanced prompt from build_sen_prompt().
        """
        return build_sen_prompt(learner_profile, self.get_strategy(), query)

def build_agent_registry() -> dict[TutoringStrategy, BaseTutoringAgent]:
    """Construct the strategy-to-agent lookup used by the router and
    RL Meta-Agent.

    Returns
    -------
    dict[TutoringStrategy, BaseTutoringAgent]
        One entry per TutoringStrategy member, mapping to a fresh
        instance of its corresponding agent class.

    Raises
    ------
    AssertionError
        If the resulting registry does not have exactly one entry
        per TutoringStrategy member — a coverage gap here would mean
        the router could select a strategy with no agent to execute
        it, which should fail loudly at construction time rather
        than silently at routing time.
    """
    registry: dict[TutoringStrategy, BaseTutoringAgent] = {
        TutoringStrategy.PEDAGOGICAL: PedagogicalAgent(),
        TutoringStrategy.TECHNICAL: TechnicalAgent(),
        TutoringStrategy.ANALYSIS: AnalysisAgent(),
        TutoringStrategy.EMPATHIC: EmpathicAgent(),
        TutoringStrategy.ASD_SPECIALIZED: ASDTutoringAgent(),
        TutoringStrategy.DYSLEXIA_SPECIALIZED: DyslexiaTutoringAgent(),
        TutoringStrategy.ADHD_SPECIALIZED: ADHDTutoringAgent(),
    }

    missing_strategies = set(TutoringStrategy) - set(registry.keys())
    assert not missing_strategies, (
        f"Agent registry is missing coverage for: {missing_strategies}. "
        f"Every TutoringStrategy member must map to an agent instance."
    )

    return registry

def get_agent_for_strategy(strategy: TutoringStrategy) -> BaseTutoringAgent:
    """Look up the agent instance responsible for a given strategy.

    Parameters
    ----------
    strategy : TutoringStrategy
        The strategy selected by the router.

    Returns
    -------
    BaseTutoringAgent
        The agent instance registered for that strategy.

    Raises
    ------
    KeyError
        If strategy is not in AGENT_REGISTRY — should not occur given
        build_agent_registry()'s coverage assertion, but surfaces
        clearly if TutoringStrategy is ever extended without
        rebuilding the registry.
    """
    if strategy not in AGENT_REGISTRY:
        raise KeyError(
            f"No agent registered for strategy {strategy!r}. "
            f"Update build_agent_registry() if a new "
            f"TutoringStrategy member was added."
        )
    return AGENT_REGISTRY[strategy]

def run_full_agent_layer_smoke_test(
    query: str,
    registry: dict[TutoringStrategy, BaseTutoringAgent],
) -> pd.DataFrame:
    """Call every agent in the registry once with the same query,
    pairing each with an appropriate learner profile, and tabulate
    the results.

    Parameters
    ----------
    query : str
        The shared test query sent to every agent.
    registry : dict[TutoringStrategy, BaseTutoringAgent]
        The agent registry to exercise (AGENT_REGISTRY).

    Returns
    -------
    pd.DataFrame
        One row per agent, with columns: strategy, agent_name,
        learner_type_used, latency_seconds, response_preview,
        cognitive_load, scaffolding_score, zpd_alignment,
        sdt_overall.

    Notes
    -----
    The four ELA-Tutor-original agents are tested against ASD_PROFILE
    (an arbitrary but fixed choice — any profile would do, since
    those four agents don't specialise by learner type). Each of the
    three SEN agents is tested against its own matching profile, so
    the response reflects the specialisation it was built for.
    """
    # Map each strategy to the profile it should be tested with.
    profile_for_strategy: dict[TutoringStrategy, LearnerProfile] = {
        TutoringStrategy.PEDAGOGICAL: ASD_PROFILE,
        TutoringStrategy.TECHNICAL: ASD_PROFILE,
        TutoringStrategy.ANALYSIS: ASD_PROFILE,
        TutoringStrategy.EMPATHIC: ASD_PROFILE,
        TutoringStrategy.ASD_SPECIALIZED: ASD_PROFILE,
        TutoringStrategy.DYSLEXIA_SPECIALIZED: DYSLEXIA_PROFILE,
        TutoringStrategy.ADHD_SPECIALIZED: ADHD_PROFILE,
    }

    rows: list[dict[str, object]] = []

    for strategy, agent in registry.items():
        profile = profile_for_strategy[strategy]
        response = agent.respond(query=query, learner_profile=profile)

        # Ad-hoc theory scoring for diagnostic visibility only — this
        # is NOT the real reward calculation (Phase 7's job); it's a
        # quick sanity check that response text is substantial enough
        # for the theory functions to run against meaningfully.
        clt_result = assess_cognitive_load_for_learner(response.text, profile)
        scaffolding_result = assess_scaffolding_for_learner(response.text, profile)
        zpd_result = assess_zpd_alignment(response.text, KnowledgeLevel.INTERMEDIATE)
        sdt_result = sdt_motivation_score(response.text, profile.motivation_style)

        rows.append({
            "strategy": strategy.value,
            "agent_name": type(agent).__name__,
            "learner_type_used": profile.learner_type.value,
            "latency_seconds": round(response.latency_seconds, 3),
            "response_preview": response.text[:60] + ("..." if len(response.text) > 60 else ""),
            "cognitive_load": clt_result.load_score,
            "scaffolding_score": scaffolding_result.scaffolding_score,
            "zpd_alignment": zpd_result.alignment_score,
            "sdt_overall": sdt_result.overall_motivation_score,
        })

    return pd.DataFrame(rows)


# ==========================================================================
# SECTION: REWARD FUNCTION
# Phase 7 — reward components, learning-gain estimator, theory-grounded reward.
# ==========================================================================

@dataclass(frozen=True)
class RewardComponents:
    """The six named dimensions combined into a single scalar reward
    by the reward function.

    Every field here corresponds exactly to one key in
    REWARD_CONFIG.as_dict() — this alignment is checked
    explicitly in this cell's verification, since a mismatch between
    the two would silently break the weighted sum in the reward function.

    Attributes
    ----------
    learning_gain : float
        0-1 estimate of how much the learner's understanding improved,
        from estimate_learning_gain().
    cognitive_load : float
        0-1 score from assess_cognitive_load_for_learner(),
        inverted before use in the reward (lower load = better, but
        stored here as the raw load score — inversion happens in
        the reward function, not here, to keep this dataclass a faithful record
        of raw component values for later inspection/debugging).
    scaffolding : float
        0-1 score from assess_scaffolding_for_learner().
    zpd : float
        0-1 alignment score from assess_zpd_alignment().
    engagement : float
        0-1 score from sdt_motivation_score().
    sen_compliance : float
        0-1 score from assess_udl_compliance() (using
        overall_compliant as a 1.0/0.0 signal, or the finer-grained
        modality_alignment_score — decided explicitly in the reward function,
        not assumed here).

    Notes
    -----
    All six fields are validated to fall within [0, 1] in
    __post_init__ — a value outside this range would indicate a bug
    in one of the five upstream theory functions or the learning
    gain estimator, and should fail loudly here rather than silently
    producing an out-of-range reward later.
    """
    learning_gain: float
    cognitive_load: float
    scaffolding: float
    zpd: float
    engagement: float
    sen_compliance: float

    def __post_init__(self) -> None:
        """Validate every component falls within [0, 1].

        Raises
        ------
        ValueError
            If any field is outside [0, 1], naming the offending
            field and its value.
        """
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if not (0.0 <= value <= 1.0):
                raise ValueError(
                    f"RewardComponents.{field_name} must be in [0, 1], got {value}."
                )

    def as_dict(self) -> dict[str, float]:
        """Return all six components as a plain dict, keyed
        identically to REWARD_CONFIG.as_dict().

        Returns
        -------
        dict[str, float]
            Mapping of component name to its value.
        """
        return {
            "learning_gain": self.learning_gain,
            "cognitive_load": self.cognitive_load,
            "scaffolding": self.scaffolding,
            "zpd": self.zpd,
            "engagement": self.engagement,
            "sen_compliance": self.sen_compliance,
        }

@dataclass(frozen=True)
class LearningState:
    """A snapshot of a (simulated) learner's state at one point in
    time, used to measure change across an interaction.

    Attributes
    ----------
    confidence : float
        Self-assessed confidence in the current topic, 0-1 scale.
        In Phase 10, SimulatedLearner will generate this as part of
        its stochastic feedback model.
    knowledge_level : KnowledgeLevel
        Inferred knowledge level (reusing enum), providing
        a coarser, ordinal signal alongside the continuous confidence
        score.
    """
    confidence: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"LearningState.confidence must be in [0, 1], got {self.confidence}."
            )

    knowledge_level: KnowledgeLevel = KnowledgeLevel.BASIC

_KNOWLEDGE_LEVEL_ORDINAL: dict[KnowledgeLevel, int] = {
    KnowledgeLevel.BASIC: 0,
    KnowledgeLevel.INTERMEDIATE: 1,
    KnowledgeLevel.ADVANCED: 2,
}

def estimate_learning_gain(
    pre_state: LearningState,
    post_state: LearningState,
    confidence_weight: float = 0.6,
    knowledge_level_weight: float = 0.4,
) -> float:
    """Estimate learning gain from a before/after LearningState pair.

    Combines two signals: the change in self-assessed confidence
    (continuous, 0-1) and the change in inferred knowledge level
    (ordinal, mapped to a 0-1 scale via the maximum possible jump of
    2 levels). A learner moving up one full knowledge level with no
    confidence change still registers a positive gain; a learner
    reporting higher confidence with no knowledge-level change also
    registers a (smaller-weighted) positive gain — the two signals
    are complementary, not redundant.

    Parameters
    ----------
    pre_state : LearningState
        The learner's state before the interaction.
    post_state : LearningState
        The learner's state after the interaction.
    confidence_weight : float, default 0.6
        Relative weight on the confidence-delta signal.
    knowledge_level_weight : float, default 0.4
        Relative weight on the knowledge-level-delta signal. Must
        sum to 1.0 with confidence_weight.

    Returns
    -------
    float
        Estimated learning gain, clipped to [0, 1]. A negative raw
        delta (the learner's state got worse) clips to 0.0 rather
        than going negative, since RewardComponents
        requires all fields in [0, 1] — a regression is treated as
        "no measurable gain," not embedded as a separate negative
        reward signal here (the reward function has its
        own mechanism for penalising poor responses via the other
        five components).

    Raises
    ------
    ValueError
        If confidence_weight and knowledge_level_weight do not sum
        to 1.0 (within floating-point tolerance).
    """
    if not (0.999 <= confidence_weight + knowledge_level_weight <= 1.001):
        raise ValueError(
            f"confidence_weight + knowledge_level_weight must sum to 1.0, "
            f"got {confidence_weight + knowledge_level_weight:.4f}."
        )

    confidence_delta = post_state.confidence - pre_state.confidence

    pre_ordinal = _KNOWLEDGE_LEVEL_ORDINAL[pre_state.knowledge_level]
    post_ordinal = _KNOWLEDGE_LEVEL_ORDINAL[post_state.knowledge_level]
    knowledge_level_delta = (post_ordinal - pre_ordinal) / 2.0  # normalise by max possible jump

    combined = (confidence_delta * confidence_weight) + (knowledge_level_delta * knowledge_level_weight)
    return round(max(min(combined, 1.0), 0.0), 4)

def _compute_cognitive_load_component(
    response_text: str,
    learner_profile: LearnerProfile,
) -> float:
    """Convert a cognitive load assessment into a reward component.

    Rewards staying under the learner's threshold (score approaches
    1.0 as load decreases), and applies an additional penalty if the
    threshold is exceeded — reflecting that exceeding a learner's
    stated cognitive load tolerance is a more serious failure than
    simply being moderately complex.

    Parameters
    ----------
    response_text : str
        The agent's response text.
    learner_profile : LearnerProfile
        The learner this response was generated for.

    Returns
    -------
    float
        Reward component in [0, 1]; higher is better (lower load,
        under threshold).
    """
    clt_result = assess_cognitive_load_for_learner(response_text, learner_profile)
    base_score = 1.0 - clt_result.load_score
    if clt_result.exceeds_threshold:
        base_score = max(0.0, base_score - 0.30)
    return round(max(min(base_score, 1.0), 0.0), 4)

def _compute_sen_compliance_component(
    response_text: str,
    learner_profile: LearnerProfile,
) -> float:
    """Convert a UDL compliance assessment into a reward component.

    Combines modality alignment with a sensory-friendliness penalty:
    a response that matches the learner's preferred modality but uses
    harsh, sensory-inappropriate tone is only given half credit for
    the modality match, reflecting that both dimensions matter
    jointly, not independently.

    Parameters
    ----------
    response_text : str
        The agent's response text.
    learner_profile : LearnerProfile
        The learner this response was generated for.

    Returns
    -------
    float
        Reward component in [0, 1].
    """
    udl_result = assess_udl_compliance(response_text, learner_profile)
    sensory_multiplier = 1.0 if udl_result.sensory_compliant else 0.5
    combined = udl_result.modality_alignment_score * sensory_multiplier
    return round(max(min(combined, 1.0), 0.0), 4)

def compute_reward_components(
    response: AgentResponse,
    learner_profile: LearnerProfile,
    knowledge_level: KnowledgeLevel,
    pre_state: LearningState,
    post_state: LearningState,
) -> RewardComponents:
    """Compute all six RewardComponents for a single interaction.

    Parameters
    ----------
    response : AgentResponse
        The agent's generated response (its .text is scored by four
        of the six components).
    learner_profile : LearnerProfile
        The learner this response was generated for.
    knowledge_level : KnowledgeLevel
        The learner's inferred knowledge level, used for the ZPD
        alignment component.
    pre_state : LearningState
        The learner's state before this interaction.
    post_state : LearningState
        The learner's state after this interaction.

    Returns
    -------
    RewardComponents
        All six components, each individually in [0, 1].
    """
    learning_gain = estimate_learning_gain(pre_state, post_state)
    cognitive_load = _compute_cognitive_load_component(response.text, learner_profile)
    scaffolding_result = assess_scaffolding_for_learner(response.text, learner_profile)
    zpd_result = assess_zpd_alignment(response.text, knowledge_level)
    sdt_result = sdt_motivation_score(response.text, learner_profile.motivation_style)
    sen_compliance = _compute_sen_compliance_component(response.text, learner_profile)

    return RewardComponents(
        learning_gain=learning_gain,
        cognitive_load=cognitive_load,
        scaffolding=scaffolding_result.scaffolding_score,
        zpd=zpd_result.alignment_score,
        engagement=sdt_result.overall_motivation_score,
        sen_compliance=sen_compliance,
    )

def calculate_theory_grounded_reward(
    response: AgentResponse,
    learner_profile: LearnerProfile,
    knowledge_level: KnowledgeLevel,
    pre_state: LearningState,
    post_state: LearningState,
    config: RewardConfig = REWARD_CONFIG,
) -> tuple[float, RewardComponents]:
    """Compute the final scalar reward for a single interaction,
    replacing ELA Tutor's Equation 1 (R in {+1, 0, -1}).

    Also populates response.theory_scores in place (AgentResponse,
    the logger, is deliberately mutable for exactly this purpose), so
    the response object itself carries a record of how it was scored
    without the caller needing to track components separately.

    Parameters
    ----------
    response : AgentResponse
        The agent's generated response. Mutated: .theory_scores is
        set to the computed RewardComponents.as_dict().
    learner_profile : LearnerProfile
        The learner this response was generated for.
    knowledge_level : KnowledgeLevel
        The learner's inferred knowledge level.
    pre_state : LearningState
        Learner state before this interaction.
    post_state : LearningState
        Learner state after this interaction.
    config : RewardConfig, default REWARD_CONFIG
        The reward-component weights to apply.

    Returns
    -------
    tuple[float, RewardComponents]
        (scalar_reward, components) — scalar_reward is the weighted
        sum, guaranteed in [0, 1] since every component and every
        weight is individually in [0, 1] and weights sum to 1.0.
    """
    components = compute_reward_components(
        response, learner_profile, knowledge_level, pre_state, post_state
    )
    weights = config.as_dict()
    component_values = components.as_dict()

    scalar_reward = sum(
        component_values[key] * weights[key] for key in weights
    )
    scalar_reward = round(scalar_reward, 4)

    response.theory_scores = component_values

    return scalar_reward, components

def _fixed_learning_states() -> tuple[LearningState, LearningState]:
    """Shared pre/post LearningState pair for tests that aren't
    specifically about the learning_gain component — kept constant
    (no change) so learning_gain contributes a fixed, known 0.0 to
    every test below, isolating attention to the component actually
    under test.

    Returns
    -------
    tuple[LearningState, LearningState]
        (pre_state, post_state), both identical (zero gain).
    """
    state = LearningState(confidence=0.50, knowledge_level=KnowledgeLevel.INTERMEDIATE)
    return state, state


# ==========================================================================
# SECTION: STATE & ROUTING
# Phase 8 — TutoringState, query classifier, sentiment, heuristic router, orchestrator.
# ==========================================================================

class EmotionalState(Enum):
    """A learner's inferred emotional state during an interaction.

    Mirrors ELA Tutor's emotional state inference (§2.3, Figure 4's
    "Semantic Analysis: Positive/Negative Feedback" branches).
    """
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"

@dataclass(frozen=True)
class TutoringState:
    """The router's complete state representation for one interaction.

    frozen=True (combined with all three fields being Enum members,
    which are themselves hashable) makes TutoringState hashable,
    allowing direct use as a Q-table dictionary key without
    any additional serialisation step.

    Attributes
    ----------
    knowledge_level : KnowledgeLevel
        The learner's inferred knowledge level for the current topic.
        Reuses enum rather than redefining it.
    emotional_state : EmotionalState
        The learner's inferred emotional state for this interaction.
    learner_type : LearnerType
        Which SEN category this learner belongs to. This third
        dimension extends ELA Tutor's original two-dimensional state.
    """
    knowledge_level: KnowledgeLevel
    emotional_state: EmotionalState
    learner_type: LearnerType

    def summary(self) -> str:
        """Return a short, human-readable representation, useful for
        print statements and Q-table inspection in later phases.

        Returns
        -------
        str
            A formatted summary string.
        """
        return (
            f"({self.learner_type.value}, {self.knowledge_level.value}, "
            f"{self.emotional_state.value})"
        )

def enumerate_all_states() -> list[TutoringState]:
    """Generate every possible TutoringState — the full state space.

    Returns
    -------
    list[TutoringState]
        All 3 x 3 x 3 = 27 composite states (KnowledgeLevel x
        EmotionalState x LearnerType).
    """
    return [
        TutoringState(knowledge_level=k, emotional_state=e, learner_type=l)
        for k, e, l in product(KnowledgeLevel, EmotionalState, LearnerType)
    ]

class QueryType(Enum):
    """The category of request a learner's query represents.

    Mirrors ELA Tutor's implicit query categorisation (§2.2:
    "conceptual requests, practical problem solving, feedback on
    academic performance, or requests for motivational support").
    """
    CONCEPTUAL = "conceptual"
    PROCEDURAL = "procedural"
    FEEDBACK_REQUEST = "feedback_request"
    EMOTIONAL_SUPPORT = "emotional_support"

class UrgencyLevel(Enum):
    """How time-sensitive or urgent a query appears to be."""
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"

@dataclass(frozen=True)
class QueryClassification:
    """The structured output of classifying a learner's raw query.

    Attributes
    ----------
    query_type : QueryType
        The category of request.
    urgency : UrgencyLevel
        How urgent the query appears.
    topic : str
        A short free-text label for the subject matter (e.g. "loops",
        "variables") — kept as free text rather than an enum, since
        the space of possible topics is open-ended and outside the
        scope of this framework to enumerate.
    complexity_estimate : float
        0-1 rough estimate of how complex the underlying topic is,
        independent of how it should be explained (a separate concern,
        applied to the *response*, not the query).
    used_fallback : bool
        True if this classification came from the fail-safe default
        rather than a successfully parsed LLM judgment — surfaced
        explicitly so Phase 11 evaluation can report how often
        classification reliability was a factor, rather than this
        being silently invisible.
    """
    query_type: QueryType
    urgency: UrgencyLevel
    topic: str
    complexity_estimate: float
    used_fallback: bool = False

_FALLBACK_CLASSIFICATION_TEMPLATE: dict[str, object] = {
    "query_type": QueryType.CONCEPTUAL,
    "urgency": UrgencyLevel.LOW,
    "topic": "general",
    "complexity_estimate": 0.5,
}

def _build_classification_prompt(query: str) -> tuple[str, str]:
    """Build the system/user prompt pair for query classification.

    Parameters
    ----------
    query : str
        The learner's raw query text.

    Returns
    -------
    tuple[str, str]
        (system_prompt, user_prompt).
    """
    valid_types = ", ".join(t.value for t in QueryType)
    valid_urgencies = ", ".join(u.value for u in UrgencyLevel)

    system_prompt = (
        "You are a query classification agent for an educational tutoring "
        "system. Classify the learner's message. Respond with ONLY a JSON "
        "object, no other text, in exactly this format: "
        f'{{"query_type": one of [{valid_types}], '
        f'"urgency": one of [{valid_urgencies}], '
        '"topic": "a short 1-3 word topic label", '
        '"complexity_estimate": a number between 0.0 and 1.0}. '
        "query_type meanings: conceptual = asking what/why something is; "
        "procedural = asking how to do something; feedback_request = "
        "sharing an attempt and asking if it's correct; "
        "emotional_support = expressing frustration or discouragement "
        "rather than asking a content question."
    )
    user_prompt = f"Classify this learner message:\n\"\"\"\n{query}\n\"\"\""
    return system_prompt, user_prompt

def _parse_classification_judgment(raw_text: str) -> dict[str, object] | None:
    """Defensively parse the classifier LLM's JSON response.

    Parameters
    ----------
    raw_text : str
        The raw text returned by query_llm().

    Returns
    -------
    dict[str, object] | None
        The parsed judgment dict if valid and complete, else None.
    """
    required_keys = {"query_type", "urgency", "topic", "complexity_estimate"}
    try:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            cleaned = cleaned.removeprefix("json").strip()

        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict) or not required_keys.issubset(parsed.keys()):
            return None
        if parsed["query_type"] not in [t.value for t in QueryType]:
            return None
        if parsed["urgency"] not in [u.value for u in UrgencyLevel]:
            return None
        if not isinstance(parsed["complexity_estimate"], (int, float)):
            return None
        if not (0.0 <= float(parsed["complexity_estimate"]) <= 1.0):
            return None
        return parsed
    except (json.JSONDecodeError, ValueError, TypeError):
        return None

def classify_query(query: str) -> QueryClassification:
    """Classify a learner's raw query into type, urgency, topic, and
    complexity, reproducing ELA Tutor's AI Prompt and Receiving Agent
    (Table 3).

    Parameters
    ----------
    query : str
        The learner's raw query text.

    Returns
    -------
    QueryClassification
        The classification result. Falls back to a conservative
        default (used_fallback=True) if the LLM call fails or its
        response cannot be parsed.

    Raises
    ------
    ValueError
        If query is empty or whitespace-only.
    """
    if not query or not query.strip():
        raise ValueError("Cannot classify an empty query.")

    system_prompt, user_prompt = _build_classification_prompt(query)

    try:
        raw_judgment = query_llm(prompt=user_prompt, system_prompt=system_prompt)
    except LLMQueryError:
        return QueryClassification(**_FALLBACK_CLASSIFICATION_TEMPLATE, used_fallback=True)

    parsed = _parse_classification_judgment(raw_judgment)
    if parsed is None:
        return QueryClassification(**_FALLBACK_CLASSIFICATION_TEMPLATE, used_fallback=True)

    return QueryClassification(
        query_type=QueryType(parsed["query_type"]),
        urgency=UrgencyLevel(parsed["urgency"]),
        topic=str(parsed["topic"]),
        complexity_estimate=float(parsed["complexity_estimate"]),
        used_fallback=False,
    )

@dataclass(frozen=True)
class SentimentResult:
    """The structured output of inferring a learner's emotional state.

    Attributes
    ----------
    emotional_state : EmotionalState
        The inferred state (reuses enum).
    confidence : float
        0-1 confidence in this classification, as self-reported by
        the LLM judgment — used only for diagnostic visibility,
        not as a routing threshold (unlike the RL confidence-gating,
        which is a separate, purpose-built mechanism).
    used_fallback : bool
        True if this result came from the fail-safe NEUTRAL default
        rather than a successfully parsed LLM judgment.
    """
    emotional_state: EmotionalState
    confidence: float
    used_fallback: bool = False

def _build_sentiment_prompt(query: str) -> tuple[str, str]:
    """Build the system/user prompt pair for sentiment inference.

    Parameters
    ----------
    query : str
        The learner's raw query text.

    Returns
    -------
    tuple[str, str]
        (system_prompt, user_prompt).
    """
    system_prompt = (
        "You are an emotional state classifier for an educational tutoring "
        "system. Classify the emotional state expressed in the learner's "
        "message. Respond with ONLY a JSON object, no other text, in "
        'exactly this format: {"emotional_state": one of '
        '["positive", "neutral", "negative"], "confidence": a number '
        "between 0.0 and 1.0}. positive = satisfaction, gratitude, or "
        "success ('thank you', 'that worked', 'got it'); negative = "
        "frustration, confusion, or discouragement ('I don't understand', "
        "'this is confusing', 'I give up'); neutral = a plain question or "
        "statement with no clear emotional signal either way."
    )
    user_prompt = f"Classify the emotional state in this message:\n\"\"\"\n{query}\n\"\"\""
    return system_prompt, user_prompt

def _parse_sentiment_judgment(raw_text: str) -> dict[str, object] | None:
    """Defensively parse the sentiment classifier's JSON response.

    Parameters
    ----------
    raw_text : str
        The raw text returned by query_llm().

    Returns
    -------
    dict[str, object] | None
        The parsed judgment dict if valid and complete, else None.
    """
    required_keys = {"emotional_state", "confidence"}
    valid_states = {"positive", "neutral", "negative"}
    try:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            cleaned = cleaned.removeprefix("json").strip()

        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict) or not required_keys.issubset(parsed.keys()):
            return None
        if parsed["emotional_state"] not in valid_states:
            return None
        if not isinstance(parsed["confidence"], (int, float)):
            return None
        if not (0.0 <= float(parsed["confidence"]) <= 1.0):
            return None
        return parsed
    except (json.JSONDecodeError, ValueError, TypeError):
        return None

def infer_emotional_state(query: str) -> SentimentResult:
    """Infer a learner's emotional state from their message text,
    reproducing ELA Tutor's semantic feedback analysis (§2.3, Figure 4).

    Parameters
    ----------
    query : str
        The learner's raw query text.

    Returns
    -------
    SentimentResult
        The inferred emotional state and confidence. Falls back to
        EmotionalState.NEUTRAL (used_fallback=True) if the LLM call
        fails or its response cannot be parsed — a deliberately safe
        default, since NEUTRAL doesn't trigger EmpathicAgent routing
        but also doesn't falsely suppress it the way defaulting to
        POSITIVE would.

    Raises
    ------
    ValueError
        If query is empty or whitespace-only.
    """
    if not query or not query.strip():
        raise ValueError("Cannot infer emotional state of an empty query.")

    system_prompt, user_prompt = _build_sentiment_prompt(query)

    try:
        raw_judgment = query_llm(prompt=user_prompt, system_prompt=system_prompt)
    except LLMQueryError:
        return SentimentResult(
            emotional_state=EmotionalState.NEUTRAL, confidence=0.0, used_fallback=True
        )

    parsed = _parse_sentiment_judgment(raw_judgment)
    if parsed is None:
        return SentimentResult(
            emotional_state=EmotionalState.NEUTRAL, confidence=0.0, used_fallback=True
        )

    return SentimentResult(
        emotional_state=EmotionalState(parsed["emotional_state"]),
        confidence=float(parsed["confidence"]),
        used_fallback=False,
    )

_LEARNER_TYPE_TO_SEN_STRATEGY: dict[LearnerType, TutoringStrategy] = {
    LearnerType.ASD: TutoringStrategy.ASD_SPECIALIZED,
    LearnerType.DYSLEXIA: TutoringStrategy.DYSLEXIA_SPECIALIZED,
    LearnerType.ADHD: TutoringStrategy.ADHD_SPECIALIZED,
}

def heuristic_route(
    state: TutoringState,
    classification: QueryClassification,
) -> TutoringStrategy:
    """Deterministically select a TutoringStrategy from state and
    query classification, with no learned component.

    Priority order (checked top to bottom, first match wins):
    1. NEGATIVE emotional state -> EMPATHIC, regardless of learner
       type or query type — emotional support takes precedence.
    2. FEEDBACK_REQUEST query type -> ANALYSIS, regardless of learner
       type — evaluating a stated attempt is the same task whoever
       is asking.
    3. EMOTIONAL_SUPPORT query type -> EMPATHIC — the query itself
       signals a need for support even if sentiment wasn't already
       caught by rule 1 (e.g. borderline-neutral phrasing of distress).
    4. CONCEPTUAL or PROCEDURAL query type -> the learner's matching
       SEN-specialised strategy, via _LEARNER_TYPE_TO_SEN_STRATEGY.

    Parameters
    ----------
    state : TutoringState
        The current interaction's state (knowledge level, emotional
        state, learner type).
    classification : QueryClassification
        The classified query (type, urgency, topic, complexity).

    Returns
    -------
    TutoringStrategy
        The deterministically selected strategy.
    """
    if state.emotional_state == EmotionalState.NEGATIVE:
        return TutoringStrategy.EMPATHIC

    if classification.query_type == QueryType.FEEDBACK_REQUEST:
        return TutoringStrategy.ANALYSIS

    if classification.query_type == QueryType.EMOTIONAL_SUPPORT:
        return TutoringStrategy.EMPATHIC

    # CONCEPTUAL or PROCEDURAL: route to this learner's SEN-specialised
    # strategy. _LEARNER_TYPE_TO_SEN_STRATEGY covers all LearnerType
    # members (verified below), so this lookup cannot fail for a
    # correctly-constructed TutoringState.
    return _LEARNER_TYPE_TO_SEN_STRATEGY[state.learner_type]

@dataclass(frozen=True)
class RoutingDecision:
    """The complete record of one routing decision, bundling every
    intermediate artefact for logging and Phase 11 evaluation.

    Attributes
    ----------
    state : TutoringState
        The composite state used for this decision.
    classification : QueryClassification
        The query's classification (type, urgency, topic, complexity).
    sentiment : SentimentResult
        The inferred emotional state and confidence.
    selected_strategy : TutoringStrategy
        The strategy chosen for this interaction.
    selected_agent : BaseTutoringAgent
        The concrete agent instance corresponding to selected_strategy.
    decision_basis : str
        Either "heuristic" (this cell's only path for now) or
        "rl_policy" (added in select_action(), Phase 9) — tracked as a plain
        string rather than an enum since select_action() will be the first
        and only place besides here that needs to set it, and a
        two-value string is simpler than adding another enum for it.
    """
    state: TutoringState
    classification: QueryClassification
    sentiment: SentimentResult
    selected_strategy: TutoringStrategy
    selected_agent: BaseTutoringAgent
    decision_basis: str

class IntelligentRouter:
    """Central decision node coordinating query classification,
    sentiment inference, and strategy selection, per ELA Tutor
    §2.1.3.

    The final routing behaviour is hybrid: route() first consults a
    confidence-gated Q-learning policy (via select_action()) and falls
    back to heuristic_route() when the learned policy has insufficient
    confidence for the current state. The base route() defined in this
    class implements the heuristic path; the confidence-gated RL layer
    is bound onto route() later in this module (see _route_with_rl),
    presenting a single route() entry point to callers.
    """

    def __init__(
        self,
        agent_registry: dict[TutoringStrategy, BaseTutoringAgent] = None,
    ) -> None:
        self.agent_registry = agent_registry if agent_registry is not None else AGENT_REGISTRY

    def route(
        self,
        query: str,
        learner_profile: LearnerProfile,
        knowledge_level: KnowledgeLevel,
    ) -> RoutingDecision:
        """Route a learner query to a strategy and agent.

        Parameters
        ----------
        query : str
            The learner's raw query text.
        learner_profile : LearnerProfile
            The learner this interaction is for.
        knowledge_level : KnowledgeLevel
            The learner's current inferred knowledge level, supplied
            by the caller (in Phase 10, from SimulatedLearner's
            tracked LearningState) rather than inferred here from a
            single message.

        Returns
        -------
        RoutingDecision
            The complete decision record, including all intermediate
            classification/sentiment artefacts for logging.

        Raises
        ------
        ValueError
            If query is empty or whitespace-only (propagated from
            classify_query() / infer_emotional_state()).
        """
        classification = classify_query(query)
        sentiment = infer_emotional_state(query)

        state = TutoringState(
            knowledge_level=knowledge_level,
            emotional_state=sentiment.emotional_state,
            learner_type=learner_profile.learner_type,
        )

        selected_strategy = heuristic_route(state, classification)
        selected_agent = get_agent_for_strategy(selected_strategy)

        return RoutingDecision(
            state=state,
            classification=classification,
            sentiment=sentiment,
            selected_strategy=selected_strategy,
            selected_agent=selected_agent,
            decision_basis="heuristic",
        )

_branch_test_queries: dict[str, str] = {
    "negative_emotion": "I don't understand this at all, it's too confusing.",
    "feedback_request": "I wrote 'for i in range(10): print(i)' — did I do that right?",
    "emotional_support": "I feel like I'm never going to get this.",
    "conceptual_or_procedural": "What is a for loop used for?",
}

def run_router_verification_sweep() -> pd.DataFrame:
    """Run the router across every (branch_query, learner_type)
    combination, tabulating the results.

    Returns
    -------
    pd.DataFrame
        One row per combination, with columns: branch, learner_type,
        classified_query_type, sentiment, selected_strategy,
        resolved_agent, decision_basis, agent_matches_strategy.
    """
    rows: list[dict[str, object]] = []

    for branch_label, query in _branch_test_queries.items():
        for profile_label, profile in _all_profiles_for_sweep.items():
            decision = INTELLIGENT_ROUTER.route(
                query=query,
                learner_profile=profile,
                knowledge_level=KnowledgeLevel.INTERMEDIATE,
            )
            agent_matches = decision.selected_agent.get_strategy() == decision.selected_strategy
            rows.append({
                "branch": branch_label,
                "learner_type": profile_label,
                "classified_query_type": decision.classification.query_type.value,
                "sentiment": decision.sentiment.emotional_state.value,
                "selected_strategy": decision.selected_strategy.value,
                "resolved_agent": type(decision.selected_agent).__name__,
                "decision_basis": decision.decision_basis,
                "agent_matches_strategy": agent_matches,
            })

    return pd.DataFrame(rows)


# ==========================================================================
# SECTION: RL / Q-LEARNING
# Phase 9 — action space, Q-table, update rule, confidence-gated policy, RL wiring.
# ==========================================================================

ACTION_SPACE: Final[tuple[TutoringStrategy, ...]] = tuple(TutoringStrategy)

class QLearningTable:
    """Tabular Q-value and visit-count storage for the RL Meta-Agent.

    Uses defaultdict internally so any (state, action) pair not yet
    explicitly set reads as Q=0.0 / visits=0 without needing
    pre-population of all 189 entries — though this cell does
    pre-populate them explicitly (see initialise_all_entries()) for
    verification purposes and to make the table's full size visible
    up front, rather than relying on defaultdict's lazy behaviour to
    obscure how many entries actually exist.
    """

    def __init__(self) -> None:
        self._q_values: dict[tuple[TutoringState, TutoringStrategy], float] = defaultdict(float)
        self._visit_counts: dict[tuple[TutoringState, TutoringStrategy], int] = defaultdict(int)

    def get_q_value(self, state: TutoringState, action: TutoringStrategy) -> float:
        """Read the current Q-value for a state-action pair.

        Parameters
        ----------
        state : TutoringState
            The state.
        action : TutoringStrategy
            The action.

        Returns
        -------
        float
            The current Q-value, 0.0 if never updated.
        """
        return self._q_values[(state, action)]

    def get_visit_count(self, state: TutoringState, action: TutoringStrategy) -> int:
        """Read the current visit count for a state-action pair.

        Parameters
        ----------
        state : TutoringState
            The state.
        action : TutoringStrategy
            The action.

        Returns
        -------
        int
            The number of times this pair has been updated, 0 if never.
        """
        return self._visit_counts[(state, action)]

    def set_q_value(self, state: TutoringState, action: TutoringStrategy, value: float) -> None:
        """Directly set a Q-value, bypassing the incremental averaging
        update rule.

        Used only for initialisation (this cell) and testing — real
        updates during simulation (Phase 10) should go through update_q_value() function instead, which correctly
        combines this with visit-count-based averaging.

        Parameters
        ----------
        state : TutoringState
            The state.
        action : TutoringStrategy
            The action.
        value : float
            The Q-value to set.
        """
        self._q_values[(state, action)] = value

    def increment_visit_count(self, state: TutoringState, action: TutoringStrategy) -> int:
        """Increment and return the new visit count for a pair.

        Parameters
        ----------
        state : TutoringState
            The state.
        action : TutoringStrategy
            The action.

        Returns
        -------
        int
            The visit count after incrementing.
        """
        self._visit_counts[(state, action)] += 1
        return self._visit_counts[(state, action)]

    def initialise_all_entries(
        self,
        states: tuple[TutoringState, ...],
        actions: tuple[TutoringStrategy, ...],
    ) -> None:
        """Explicitly populate every (state, action) pair at Q=0.0,
        visits=0, rather than relying on defaultdict's lazy creation.

        Parameters
        ----------
        states : tuple[TutoringState, ...]
            The full state space.
        actions : tuple[TutoringStrategy, ...]
            The full action space.
        """
        for state in states:
            for action in actions:
                self._q_values[(state, action)] = 0.0
                self._visit_counts[(state, action)] = 0

    def size(self) -> int:
        """Return the number of explicitly-populated (state, action)
        entries.

        Returns
        -------
        int
            Count of entries in the Q-value table.
        """
        return len(self._q_values)

    def to_dataframe(self) -> pd.DataFrame:
        """Export the full table as a DataFrame, one row per
        (state, action) pair — useful for Phase 11 evaluation.

        Returns
        -------
        pd.DataFrame
            Columns: learner_type, knowledge_level, emotional_state,
            action, q_value, visit_count.
        """
        rows: list[dict[str, object]] = []
        for (state, action), q_value in self._q_values.items():
            rows.append({
                "learner_type": state.learner_type.value,
                "knowledge_level": state.knowledge_level.value,
                "emotional_state": state.emotional_state.value,
                "action": action.value,
                "q_value": q_value,
                "visit_count": self._visit_counts[(state, action)],
            })
        return pd.DataFrame(rows)

def update_q_value(
    state: TutoringState,
    action: TutoringStrategy,
    reward: float,
    q_table: Optional[QLearningTable] = None,
) -> float:
    """Update a (state, action) pair's Q-value using ELA Tutor's
    incremental averaging rule (Equations 1 and 3).

    Parameters
    ----------
    state : TutoringState
        The state this reward was observed in.
    action : TutoringStrategy
        The action (strategy) that was taken.
    reward : float
        The scalar reward for this interaction, from
        calculate_theory_grounded_reward().
    q_table : QLearningTable, default Q_TABLE
        The table to update. Defaulting to the shared Q_TABLE, but
        parameterised so Phase 10 can run isolated experiments (e.g.
        the heuristic-only baseline) against a completely
        separate table without touching the main RL run's state.

    Returns
    -------
    float
        The new Q-value after this update, rounded to 4 decimal
        places.

    Raises
    ------
    ValueError
        If reward is outside [0, 1] — since calculate_theory_grounded_
        reward() guarantees this range, a value outside it here
        signals a bug upstream, worth catching immediately rather
        than silently corrupting the Q-table.
    """
    # Resolved at call time, not def time: Q_TABLE is created by
    # bootstrap() and would otherwise be captured as None at import.
    if q_table is None:
        q_table = _require_runtime('Q_TABLE')
    if not (0.0 <= reward <= 1.0):
        raise ValueError(
            f"reward must be in [0, 1] (guaranteed by "
            f"calculate_theory_grounded_reward), got {reward}."
        )

    q_old = q_table.get_q_value(state, action)
    n = q_table.increment_visit_count(state, action)  # N after this update

    q_new = ((q_old * (n - 1)) + reward) / n
    q_new = round(q_new, 4)

    q_table.set_q_value(state, action, q_new)
    return q_new

MIN_VISITS_FOR_CONFIDENCE: Final[int] = 5

def select_action(
    state: TutoringState,
    classification: QueryClassification,
    q_table: Optional[QLearningTable] = None,
    confidence_threshold: int = MIN_VISITS_FOR_CONFIDENCE,
    action_space: tuple[TutoringStrategy, ...] = ACTION_SPACE,
) -> tuple[TutoringStrategy, str]:
    """Select an action for a state, preferring the learned RL policy
    when sufficiently confident, falling back to the heuristic
    otherwise.

    Implements Equation 2 (a* = argmax_a Q(s, a)) gated by visit
    count: computes the best-scoring action for this state across
    the full action space, and uses it only if that specific action
    has been visited at least confidence_threshold times. Otherwise,
    defers entirely to heuristic_route() (heuristic_route()).

    Parameters
    ----------
    state : TutoringState
        The current state.
    classification : QueryClassification
        The classified query, needed only for the heuristic fallback
        path (heuristic_route() signature requires it).
    q_table : QLearningTable, default Q_TABLE
        The Q-table to consult.
    confidence_threshold : int, default MIN_VISITS_FOR_CONFIDENCE
        Minimum visit count required to trust the RL policy's choice
        for this state.
    action_space : tuple[TutoringStrategy, ...], default ACTION_SPACE
        The full set of actions to maximise over.

    Returns
    -------
    tuple[TutoringStrategy, str]
        (selected_action, decision_basis), where decision_basis is
        exactly "rl_policy" or "heuristic".
    """
    # Resolved at call time, not def time: Q_TABLE is created by
    # bootstrap() and would otherwise be captured as None at import.
    if q_table is None:
        q_table = _require_runtime('Q_TABLE')
    q_values_for_state = {
        action: q_table.get_q_value(state, action) for action in action_space
    }
    best_action = max(q_values_for_state, key=q_values_for_state.get)
    best_action_visits = q_table.get_visit_count(state, best_action)

    if best_action_visits >= confidence_threshold:
        return best_action, "rl_policy"

    heuristic_action = heuristic_route(state, classification)
    return heuristic_action, "heuristic"

def _route_with_rl(
    self: IntelligentRouter,
    query: str,
    learner_profile: LearnerProfile,
    knowledge_level: KnowledgeLevel,
    q_table: QLearningTable = None,
    confidence_threshold: int = MIN_VISITS_FOR_CONFIDENCE,
) -> RoutingDecision:
    """Route a learner query using the hybrid RL/heuristic decision
    logic (replaces heuristic-only route()).

    Identical to original route() except the strategy
    selection step now calls select_action() (select_action()) instead of
    heuristic_route() directly — select_action() itself decides
    whether to trust the RL policy or fall back to the heuristic,
    and RoutingDecision.decision_basis reflects whichever path was
    actually taken for this specific interaction.

    Parameters
    ----------
    self : IntelligentRouter
        The router instance (bound automatically when called as
        router.route(...)).
    query : str
        The learner's raw query text.
    learner_profile : LearnerProfile
        The learner this interaction is for.
    knowledge_level : KnowledgeLevel
        The learner's current inferred knowledge level, supplied by
        the caller (see original design note — unchanged
        here).
    q_table : QLearningTable, optional
        The Q-table to consult. Defaults to the shared Q_TABLE if not provided — parameterised so Phase 10's
        heuristic-only baseline run can pass an
        artificially-never-confident table/threshold combination to
        force pure heuristic behaviour for that specific experimental
        condition, without needing a second router class.
    confidence_threshold : int, default MIN_VISITS_FOR_CONFIDENCE
        Passed through to select_action().

    Returns
    -------
    RoutingDecision
        Same structure as original, with decision_basis now
        genuinely reflecting "heuristic" or "rl_policy" per-call,
        rather than always being "heuristic".
    """
    resolved_q_table = q_table if q_table is not None else Q_TABLE

    classification = classify_query(query)
    sentiment = infer_emotional_state(query)

    state = TutoringState(
        knowledge_level=knowledge_level,
        emotional_state=sentiment.emotional_state,
        learner_type=learner_profile.learner_type,
    )

    selected_strategy, decision_basis = select_action(
        state, classification, q_table=resolved_q_table, confidence_threshold=confidence_threshold
    )
    selected_agent = get_agent_for_strategy(selected_strategy)

    return RoutingDecision(
        state=state,
        classification=classification,
        sentiment=sentiment,
        selected_strategy=selected_strategy,
        selected_agent=selected_agent,
        decision_basis=decision_basis,
    )

# Bind the hybrid RL/heuristic implementation as the router's route() method.
IntelligentRouter.route = _route_with_rl


# ==========================================================================
# SECTION: SIMULATION
# Phase 10 — simulated learner, episode runner, checkpointing, training loop, noise sensitivity.
# ==========================================================================

_SIMULATED_QUERY_BANK: tuple[tuple[str, str], ...] = (
    ("conceptual", "What is a variable?"),
    ("conceptual", "What is the difference between a list and a tuple?"),
    ("conceptual", "Why do we use functions in programming?"),
    ("procedural", "How do I write a for loop?"),
    ("procedural", "Show me how to define a function."),
    ("procedural", "How do I check if a number is even or odd?"),
    ("feedback_request", "I wrote 'for i in range(5): print(i)' — is that correct?"),
    ("feedback_request", "I think a variable can only store one value ever. Is that right?"),
    ("emotional_support", "I've tried this so many times and I still don't understand."),
    ("emotional_support", "This feels really hard and I don't think I'm getting it."),
)

class SimulatedLearner:
    """A stochastic simulated learner conditioned on a LearnerProfile,
    reproducing ELA Tutor's §3.2 simulation methodology.

    Tracks a current LearningState across the (potentially multiple)
    interactions of an episode, updated by process_response() based
    on how well each received response matched this learner's
    cognitive load threshold and scaffolding requirement.
    """

    def __init__(
        self,
        learner_profile: LearnerProfile,
        initial_confidence: float = 0.30,
        initial_knowledge_level: KnowledgeLevel = KnowledgeLevel.BASIC,
    ) -> None:
        """Initialise a simulated learner.

        Parameters
        ----------
        learner_profile : LearnerProfile
            The SEN profile this simulated learner represents.
        initial_confidence : float, default 0.30
            Starting confidence, deliberately low to allow room for
            measurable gain across an episode.
        initial_knowledge_level : KnowledgeLevel, default BASIC
            Starting knowledge level.
        """
        self.learner_profile = learner_profile
        self.current_state = LearningState(
            confidence=initial_confidence, knowledge_level=initial_knowledge_level
        )

    def generate_query(self) -> tuple[str, str]:
        """Generate a plausible query for this learner.

        Returns
        -------
        tuple[str, str]
            (intended_query_type, query_text) — intended_query_type
            is the label the query bank was tagged with (not a
            guarantee of how classify_query() will actually
            classify it — that's a separate, LLM-driven judgment).
        """
        return random.choice(_SIMULATED_QUERY_BANK)

    def process_response(self, response: AgentResponse) -> tuple[LearningState, LearningState]:
        """Update this learner's state based on a received response,
        returning the (pre, post) LearningState pair for reward
        computation.

        The update combines two signals: whether the response stayed
        under this learner's cognitive load threshold and
        whether it met their scaffolding requirement, each
        contributing to a base confidence delta, with Gaussian noise
        added to reflect that real learner responses to tutoring are
        variable, not deterministic. Knowledge level has a small
        probability of advancing one step if confidence crosses 0.75.

        Parameters
        ----------
        response : AgentResponse
            The response this learner is reacting to.

        Returns
        -------
        tuple[LearningState, LearningState]
            (pre_state, post_state) — pre_state is a copy of the
            state before this update; post_state is the new state
            after applying it. self.current_state is updated to
            post_state as a side effect.
        """
        pre_state = self.current_state

        clt_result = assess_cognitive_load_for_learner(response.text, self.learner_profile)
        scaffolding_result = assess_scaffolding_for_learner(response.text, self.learner_profile)

        # Base confidence delta: positive contribution for staying
        # under cognitive load threshold and meeting scaffolding
        # requirement, penalty for exceeding/missing either.
        load_contribution = 0.15 if not clt_result.exceeds_threshold else -0.10
        scaffolding_contribution = 0.15 if scaffolding_result.meets_requirement else -0.05

        # Gaussian noise reflecting natural variability in how a real
        # learner would respond to even a well-matched explanation.
        noise = random.gauss(mu=0.0, sigma=0.08)

        raw_delta = load_contribution + scaffolding_contribution + noise
        new_confidence = max(0.0, min(1.0, pre_state.confidence + raw_delta))

        # Small probability of advancing one knowledge level once
        # confidence crosses a high threshold — deliberately
        # conservative (not automatic) since a single good response
        # shouldn't reliably jump a learner a full level.
        new_knowledge_level = pre_state.knowledge_level
        if new_confidence >= 0.75 and random.random() < 0.25:
            current_ordinal = _KNOWLEDGE_LEVEL_ORDINAL[pre_state.knowledge_level]
            if current_ordinal < 2:  # not already ADVANCED
                ordinal_to_level = {v: k for k, v in _KNOWLEDGE_LEVEL_ORDINAL.items()}
                new_knowledge_level = ordinal_to_level[current_ordinal + 1]

        post_state = LearningState(confidence=round(new_confidence, 4), knowledge_level=new_knowledge_level)
        self.current_state = post_state

        return pre_state, post_state

@dataclass(frozen=True)
class EpisodeResult:
    """Structured, immutable record of one simulated episode —
    distinct from (though also feeding into) INTERACTION_LOGGER's
    more general-purpose log format, since Phase 11's evaluation
    needs quick, typed access to specific fields (reward,
    decision_basis, strategy) without re-parsing free-text log notes.

    Attributes
    ----------
    episode_id : int
        Sequential identifier for this episode within a simulation run.
    learner_type : str
        The LearnerType value this episode was for.
    query_text : str
        The simulated learner's generated query.
    intended_query_type : str
        The query bank's label for this query (not the same as
        classify_query()'s actual LLM-driven classification).
    state : TutoringState
        The constructed state for this interaction.
    selected_strategy : TutoringStrategy
        The strategy chosen by the router.
    decision_basis : str
        "heuristic" or "rl_policy".
    response_text : str
        The final (possibly ethically-revised) response text.
    ethically_revised : bool
        Whether EthicalAgent's validation changed the response.
    reward : float
        The scalar reward for this interaction.
    reward_components : dict[str, float]
        The six-dimensional breakdown.
    q_value_after : float
        The Q-value for (state, selected_strategy) after this
        episode's update.
    pre_confidence : float
        Simulated learner's confidence before this interaction.
    post_confidence : float
        Simulated learner's confidence after this interaction.
    latency_seconds : float
        Wall-clock time for the agent's response generation.
    """
    episode_id: int
    learner_type: str
    query_text: str
    intended_query_type: str
    state: TutoringState
    selected_strategy: TutoringStrategy
    decision_basis: str
    response_text: str
    ethically_revised: bool
    reward: float
    reward_components: dict[str, float]
    q_value_after: float
    pre_confidence: float
    post_confidence: float
    latency_seconds: float

def run_episode(
    learner: SimulatedLearner,
    episode_id: int,
    router: IntelligentRouter = None,
    q_table: QLearningTable = None,
    confidence_threshold: int = MIN_VISITS_FOR_CONFIDENCE,
) -> EpisodeResult:
    """Run one complete simulated episode: query -> route -> respond
    -> validate -> update learner state -> reward -> Q-update -> log.

    Parameters
    ----------
    learner : SimulatedLearner
        The simulated learner for this episode. Its current_state is
        read as the pre-interaction state and updated as a side
        effect (via process_response()) to reflect the post-
        interaction state.
    episode_id : int
        Sequential identifier for this episode, stored in the result
        and passed through to INTERACTION_LOGGER.
    router : IntelligentRouter, optional
        Defaults to the shared INTELLIGENT_ROUTER (the router/52) if not
        provided.
    q_table : QLearningTable, optional
        Defaults to the shared Q_TABLE if not provided —
        parameterised so heuristic-only baseline run can
        pass an isolated table that never accumulates enough visits
        to trigger the RL path, without needing a second router class.
    confidence_threshold : int, default MIN_VISITS_FOR_CONFIDENCE
        Passed through to the router's RL/heuristic gating.

    Returns
    -------
    EpisodeResult
        The complete structured record of this episode.
    """
    resolved_router = router if router is not None else INTELLIGENT_ROUTER
    resolved_q_table = q_table if q_table is not None else Q_TABLE

    intended_query_type, query_text = learner.generate_query()

    decision = resolved_router.route(
        query=query_text,
        learner_profile=learner.learner_profile,
        knowledge_level=learner.current_state.knowledge_level,
        q_table=resolved_q_table,
        confidence_threshold=confidence_threshold,
    )

    response = decision.selected_agent.respond(
        query=query_text, learner_profile=learner.learner_profile
    )

    validation = EthicalAgent().validate(response, learner.learner_profile)
    ethically_revised = not validation.approved
    if ethically_revised:
        response.text = validation.final_text

    pre_state, post_state = learner.process_response(response)

    reward, components = calculate_theory_grounded_reward(
        response=response,
        learner_profile=learner.learner_profile,
        knowledge_level=decision.state.knowledge_level,
        pre_state=pre_state,
        post_state=post_state,
    )

    q_value_after = update_q_value(
        state=decision.state,
        action=decision.selected_strategy,
        reward=reward,
        q_table=resolved_q_table,
    )

    INTERACTION_LOGGER.log(
        episode_id=episode_id,
        learner_type=learner.learner_profile.learner_type.value,
        query_text=query_text,
        knowledge_level=decision.state.knowledge_level.value,
        emotional_state=decision.state.emotional_state.value,
        selected_strategy=decision.selected_strategy.value,
        decision_basis=decision.decision_basis,
        agent_name=type(decision.selected_agent).__name__,
        response_text=response.text,
        response_latency_seconds=response.latency_seconds,
        reward=reward,
        reward_breakdown=components.as_dict(),
        q_score_after_update=q_value_after,
        notes="run_episode()" + (" [ethically revised]" if ethically_revised else ""),
    )

    return EpisodeResult(
        episode_id=episode_id,
        learner_type=learner.learner_profile.learner_type.value,
        query_text=query_text,
        intended_query_type=intended_query_type,
        state=decision.state,
        selected_strategy=decision.selected_strategy,
        decision_basis=decision.decision_basis,
        response_text=response.text,
        ethically_revised=ethically_revised,
        reward=reward,
        reward_components=components.as_dict(),
        q_value_after=q_value_after,
        pre_confidence=pre_state.confidence,
        post_confidence=post_state.confidence,
        latency_seconds=response.latency_seconds,
    )

def archive_and_clear_logger(logger: InteractionLogger, archive_filename: str) -> pd.DataFrame:
    """Save all current logger entries to CSV, then clear the
    logger's in-memory records.

    Parameters
    ----------
    logger : InteractionLogger
        The logger to archive and clear (INTERACTION_LOGGER).
    archive_filename : str
        Filename (within PATHS['logs']) to save the pre-clear
        contents to.

    Returns
    -------
    pd.DataFrame
        A copy of the entries that were archived and cleared, for
        immediate inspection in this cell's verification.

    Raises
    ------
    ValueError
        If the logger is already empty — clearing an empty logger
        would silently do nothing useful, which more likely signals
        this cell is being run out of order or a second time than a
        legitimate empty-logger scenario.
    """
    if len(logger) == 0:
        raise ValueError(
            "INTERACTION_LOGGER is already empty — nothing to archive. "
            "This cell may be running out of order, or has already been run."
        )

    archived_df = logger.to_dataframe().copy()
    archive_path = PATHS["logs"] / archive_filename
    archived_df.to_csv(archive_path, index=False)

    # Reset the logger's internal record list directly. This is the
    # one place in the notebook that reaches into
    # InteractionLogger's "private" _records attribute rather than
    # going through a public method — deliberately, since no public
    # clear() method exists (by design: real Phase 10 code should
    # never need to clear the logger, only this one-time
    # pre-simulation cleanup does).
    logger._records = []

    return archived_df

CHECKPOINT_DIR: Path = PATHS["outputs"] / "checkpoints"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

_CHECKPOINT_MANIFEST_PATH: Path = CHECKPOINT_DIR / "manifest.json"

def _load_manifest() -> dict[str, dict]:
    """Load the checkpoint manifest (metadata for every saved
    checkpoint), or return an empty one if none exists yet.

    Returns
    -------
    dict[str, dict]
        Mapping of checkpoint name to its metadata record.
    """
    if not _CHECKPOINT_MANIFEST_PATH.exists():
        return {}
    with open(_CHECKPOINT_MANIFEST_PATH, "r") as f:
        return json.load(f)

def _save_manifest(manifest: dict[str, dict]) -> None:
    """Persist the checkpoint manifest to disk.

    Parameters
    ----------
    manifest : dict[str, dict]
        The full manifest to write.
    """
    with open(_CHECKPOINT_MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2, default=str)

def save_checkpoint(name: str, obj: object, label: str = "") -> Path:
    """Save any Python object to disk as a pickle, recording metadata
    in the shared manifest.

    Parameters
    ----------
    name : str
        Short identifier for this checkpoint (e.g. "rl_run_results",
        "e1_generic_agent_results"). Used as the filename — should be
        unique per distinct piece of saved state; saving under an
        existing name overwrites the previous checkpoint of that name.
    obj : object
        The object to save (e.g. a list[EpisodeResult], a
        QLearningTable, a dict).
    label : str, default ""
        Optional free-text note (e.g. "150-episode RL run, seed=42")
        for human readability in the manifest without needing to
        unpickle the object.

    Returns
    -------
    Path
        The full path the checkpoint was saved to.

    Raises
    ------
    pickle.PicklingError
        If obj contains something unpicklable (e.g. a live network
        connection) — allowed to propagate rather than silently
        failing, since a silent failure here would defeat the whole
        point of this cell.
    """
    checkpoint_path = CHECKPOINT_DIR / f"{name}.pkl"

    with open(checkpoint_path, "wb") as f:
        pickle.dump(obj, f)

    manifest = _load_manifest()
    manifest[name] = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "object_type": type(obj).__name__,
        "label": label,
        "file_size_bytes": checkpoint_path.stat().st_size,
    }
    _save_manifest(manifest)

    return checkpoint_path

def load_checkpoint(name: str) -> object:
    """Load a previously saved checkpoint by name.

    Parameters
    ----------
    name : str
        The checkpoint name used when it was saved.

    Returns
    -------
    object
        The unpickled object, restored exactly as it was saved.

    Raises
    ------
    FileNotFoundError
        If no checkpoint exists under this name, with a clear message
        listing what IS available (via list_checkpoints()) rather
        than a bare pickle-module error.
    """
    checkpoint_path = CHECKPOINT_DIR / f"{name}.pkl"
    if not checkpoint_path.exists():
        available = list(_load_manifest().keys())
        raise FileNotFoundError(
            f"No checkpoint named '{name}' found at {checkpoint_path}. "
            f"Available checkpoints: {available if available else 'none yet'}."
        )
    with open(checkpoint_path, "rb") as f:
        return pickle.load(f)

def list_checkpoints() -> "pd.DataFrame":
    """Return a readable summary of every checkpoint currently on disk.

    Returns
    -------
    pd.DataFrame
        One row per checkpoint: name, saved_at, object_type, label,
        file_size_bytes.
    """
    manifest = _load_manifest()
    if not manifest:
        return pd.DataFrame(columns=["name", "saved_at", "object_type", "label", "file_size_bytes"])

    rows = [{"name": name, **meta} for name, meta in manifest.items()]
    return pd.DataFrame(rows).sort_values("saved_at").reset_index(drop=True)

def run_simulation(
    episodes_per_learner_type: int = 50,
    seed: int = GLOBAL_SEED,
    q_table: QLearningTable = None,
    router: IntelligentRouter = None,
    confidence_threshold: int = MIN_VISITS_FOR_CONFIDENCE,
    progress_interval: int = 15,
    checkpoint_filename: str = "phase10_rl_run_checkpoint.csv",
) -> tuple[list[EpisodeResult], list[dict]]:
    """Run the full multi-episode simulation, interleaved round-robin
    across all three learner types.

    Parameters
    ----------
    episodes_per_learner_type : int, default 50
        Episodes per learner type (default 50 per type = 150 total).
    seed : int, default GLOBAL_SEED
        Seed applied once at the start via set_all_seeds().
    q_table : QLearningTable, optional
        Defaults to the (freshly reset) global Q_TABLE if not given.
    router : IntelligentRouter, optional
        Defaults to the shared INTELLIGENT_ROUTER if not given.
    confidence_threshold : int, default MIN_VISITS_FOR_CONFIDENCE
        Passed through to the router's RL/heuristic gating.
    progress_interval : int, default 15
        Print a progress line and save a CSV checkpoint every N
        episodes (this is the interim CSV log checkpoint from logger, distinct from the pickle checkpoint added at the end
        of this cell).
    checkpoint_filename : str, default "phase10_rl_run_checkpoint.csv"
        Filename (within PATHS['logs']) for periodic checkpoint saves.

    Returns
    -------
    tuple[list[EpisodeResult], list[dict]]
        (results, failures).
    """
    set_all_seeds(seed)

    resolved_q_table = q_table if q_table is not None else Q_TABLE
    resolved_router = router if router is not None else INTELLIGENT_ROUTER

    learners: dict[LearnerType, SimulatedLearner] = {
        LearnerType.ASD: SimulatedLearner(ASD_PROFILE),
        LearnerType.DYSLEXIA: SimulatedLearner(DYSLEXIA_PROFILE),
        LearnerType.ADHD: SimulatedLearner(ADHD_PROFILE),
    }
    learner_order = (LearnerType.ASD, LearnerType.DYSLEXIA, LearnerType.ADHD)

    results: list[EpisodeResult] = []
    failures: list[dict[str, object]] = []
    episode_id = 0
    total_episodes = episodes_per_learner_type * len(learner_order)
    start_time = time.time()

    for round_index in range(episodes_per_learner_type):
        for learner_type in learner_order:
            episode_id += 1
            learner = learners[learner_type]

            try:
                result = run_episode(
                    learner,
                    episode_id=episode_id,
                    router=resolved_router,
                    q_table=resolved_q_table,
                    confidence_threshold=confidence_threshold,
                )
                results.append(result)
            except LLMQueryError as exc:
                failures.append({
                    "episode_id": episode_id,
                    "learner_type": learner_type.value,
                    "error": str(exc),
                })
                print(f"  Episode {episode_id} ({learner_type.value}) failed "
                      f"after retries: {exc}")
                continue

            if episode_id % progress_interval == 0 or episode_id == total_episodes:
                INTERACTION_LOGGER.save_to_csv(checkpoint_filename)

    return results, failures

def run_episode_with_reward_noise(
    learner: SimulatedLearner,
    episode_id: int,
    noise_sigma: float,
    q_table: QLearningTable,
    router: IntelligentRouter = None,
    confidence_threshold: int = MIN_VISITS_FOR_CONFIDENCE,
) -> tuple[TutoringState, TutoringStrategy, float, float]:
    """Run one episode identically to run_episode(), except
    Gaussian noise is added to the reward before the Q-table update.

    Parameters
    ----------
    learner : SimulatedLearner
        The simulated learner for this episode.
    episode_id : int
        Sequential identifier (not logged to INTERACTION_LOGGER here).
    noise_sigma : float
        Standard deviation of Gaussian noise added to the reward.
        Pass 0.0 for the clean condition.
    q_table : QLearningTable
        The isolated table this condition writes to.
    router : IntelligentRouter, optional
        Defaults to the shared INTELLIGENT_ROUTER.
    confidence_threshold : int, default MIN_VISITS_FOR_CONFIDENCE
        Passed through to routing.

    Returns
    -------
    tuple[TutoringState, TutoringStrategy, float, float]
        (state, action, clean_reward, noisy_reward_applied).

    Raises
    ------
    LLMQueryError
        Propagated if the underlying LLM call exhausts retries — NOT
        caught here. Failure handling is the caller's responsibility
        (run_noise_sensitivity_condition, below), matching the same
        separation of concerns as run_episode() and
        run_simulation() (the heuristic baseline condition).
    """
    resolved_router = router if router is not None else INTELLIGENT_ROUTER

    _, query_text = learner.generate_query()

    decision = resolved_router.route(
        query=query_text,
        learner_profile=learner.learner_profile,
        knowledge_level=learner.current_state.knowledge_level,
        q_table=q_table,
        confidence_threshold=confidence_threshold,
    )

    response = decision.selected_agent.respond(
        query=query_text, learner_profile=learner.learner_profile
    )

    validation = EthicalAgent().validate(response, learner.learner_profile)
    if not validation.approved:
        response.text = validation.final_text

    pre_state, post_state = learner.process_response(response)

    clean_reward, _ = calculate_theory_grounded_reward(
        response=response,
        learner_profile=learner.learner_profile,
        knowledge_level=decision.state.knowledge_level,
        pre_state=pre_state,
        post_state=post_state,
    )

    noisy_reward = max(0.0, min(1.0, clean_reward + random.gauss(0.0, noise_sigma)))

    update_q_value(
        state=decision.state,
        action=decision.selected_strategy,
        reward=noisy_reward,
        q_table=q_table,
    )

    return decision.state, decision.selected_strategy, clean_reward, noisy_reward

def run_noise_sensitivity_condition(
    condition_name: str,
    noise_sigma: float,
    episodes_per_learner_type: int,
    seed: int,
) -> tuple[QLearningTable, pd.DataFrame, list[dict]]:
    """Run one full noise-sensitivity condition, resumable from a
    checkpoint and checkpointing after every episode.

    Parameters
    ----------
    condition_name : str
        Checkpoint name for this condition (e.g. "noise_clean_condition").
        Used both to check for a resumable prior run and to save
        progress after each episode.
    noise_sigma : float
        Standard deviation of reward noise for this condition.
    episodes_per_learner_type : int
        Episodes per learner type for this reduced-scale check.
    seed : int
        Seed applied via set_all_seeds() on a FRESH start only — if
        resuming from a checkpoint, the seed is not reapplied, since
        doing so partway through a sequence would replay already-used
        random draws rather than continuing them.

    Returns
    -------
    tuple[QLearningTable, pd.DataFrame, list[dict]]
        (q_table, episode_log, failures) — failures is a list of
        dicts for any episode that exhausted retries, matching the heuristic baseline condition/59's failure-reporting shape.
    """
    total_target = episodes_per_learner_type * 3

    try:
        checkpoint = load_checkpoint(condition_name)
        condition_q_table = checkpoint["q_table"]
        episode_log_rows = checkpoint["episode_log"].to_dict("records")
        failures = checkpoint.get("failures", [])
        completed_episode_ids = {row["episode_id"] for row in episode_log_rows}
        print(f"  Resuming '{condition_name}' from checkpoint: "
              f"{len(completed_episode_ids)}/{total_target} episodes already done.")
    except FileNotFoundError:
        set_all_seeds(seed)
        condition_q_table = QLearningTable()
        condition_q_table.initialise_all_entries(enumerate_all_states(), ACTION_SPACE)
        episode_log_rows = []
        failures = []
        completed_episode_ids = set()
        print(f"  Starting '{condition_name}' fresh (no prior checkpoint found).")

    learners: dict[LearnerType, SimulatedLearner] = {
        LearnerType.ASD: SimulatedLearner(ASD_PROFILE),
        LearnerType.DYSLEXIA: SimulatedLearner(DYSLEXIA_PROFILE),
        LearnerType.ADHD: SimulatedLearner(ADHD_PROFILE),
    }
    learner_order = (LearnerType.ASD, LearnerType.DYSLEXIA, LearnerType.ADHD)

    episode_id = 0
    for _ in range(episodes_per_learner_type):
        for learner_type in learner_order:
            episode_id += 1

            if episode_id in completed_episode_ids:
                continue  # already done in a prior partial run

            try:
                state, action, clean_r, noisy_r = run_episode_with_reward_noise(
                    learners[learner_type],
                    episode_id=episode_id,
                    noise_sigma=noise_sigma,
                    q_table=condition_q_table,
                )
                episode_log_rows.append({
                    "episode_id": episode_id,
                    "learner_type": learner_type.value,
                    "state": state.summary(),
                    "action": action.value,
                    "clean_reward": clean_r,
                    "noisy_reward": noisy_r,
                })
            except LLMQueryError as exc:
                failures.append({
                    "episode_id": episode_id,
                    "learner_type": learner_type.value,
                    "error": str(exc),
                })
                print(f"    Episode {episode_id} ({learner_type.value}) "
                      f"failed after retries: {exc}")

            # Checkpoint after EVERY episode (success or failure) —
            # worst-case loss on interruption is now one in-flight
            # episode, not an entire condition.
            save_checkpoint(
                condition_name,
                {
                    "q_table": condition_q_table,
                    "episode_log": pd.DataFrame(episode_log_rows),
                    "failures": failures,
                },
                label=f"{condition_name}: {len(episode_log_rows)}/{total_target} "
                      f"episodes, {len(failures)} failures (in progress)",
            )

    return condition_q_table, pd.DataFrame(episode_log_rows), failures


# ==========================================================================
# SECTION: EVALUATION & ANALYSIS HELPERS
# Phases 11-12 — dataframe builders and statistical comparisons. Figure drawing stays in the notebooks.
# ==========================================================================

def build_rl_results_dataframe(results: list[EpisodeResult]) -> pd.DataFrame:
    """Flatten a list of EpisodeResult into a DataFrame for analysis.

    Parameters
    ----------
    results : list[EpisodeResult]
        Episode results from a simulation run (e.g. _simulation_results).

    Returns
    -------
    pd.DataFrame
        One row per episode, with a state_summary column added for
        convenient grouping by exact (state, strategy) pair.
    """
    rows = []
    for r in results:
        rows.append({
            "episode_id": r.episode_id,
            "learner_type": r.learner_type,
            "state_summary": r.state.summary(),
            "selected_strategy": r.selected_strategy.value,
            "decision_basis": r.decision_basis,
            "reward": r.reward,
            "q_value_after": r.q_value_after,
            "pre_confidence": r.pre_confidence,
            "post_confidence": r.post_confidence,
        })
    return pd.DataFrame(rows)

def summarise_convergence_by_strategy(results_df: pd.DataFrame) -> pd.DataFrame:
    """Build a Table-19-style summary: iterations, avg reward, final
    Q-score, and a qualitative convergence label, grouped by strategy.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output of build_rl_results_dataframe().

    Returns
    -------
    pd.DataFrame
        One row per TutoringStrategy actually used, columns:
        strategy, iterations, avg_reward, final_q_score,
        early_variance, late_variance, behavior.
    """
    summary_rows = []

    for strategy, group in results_df.groupby("selected_strategy"):
        group_sorted = group.sort_values("episode_id")
        q_sequence = group_sorted["q_value_after"].to_numpy()
        n = len(q_sequence)

        final_q_score = q_sequence[-1]
        avg_reward = group_sorted["reward"].mean()

        # Compare variance in the first third vs last third of this
        # strategy's own visit sequence, as a simple, interpretable
        # convergence signal: declining variance suggests the
        # incremental average is settling rather than oscillating.
        third = max(n // 3, 1)
        early_variance = float(np.var(q_sequence[:third])) if n >= 2 else 0.0
        late_variance = float(np.var(q_sequence[-third:])) if n >= 2 else 0.0

        if n < 3:
            behavior = "Insufficient visits for convergence assessment"
        elif late_variance < early_variance:
            behavior = "Stabilising (late variance < early variance)"
        elif late_variance == early_variance:
            behavior = "Stable (no variance change)"
        else:
            behavior = "Still fluctuating (late variance >= early variance)"

        summary_rows.append({
            "strategy": strategy,
            "iterations": n,
            "avg_reward": round(avg_reward, 4),
            "final_q_score": round(final_q_score, 4),
            "early_variance": round(early_variance, 5),
            "late_variance": round(late_variance, 5),
            "behavior": behavior,
        })

    return pd.DataFrame(summary_rows).sort_values("iterations", ascending=False).reset_index(drop=True)

def summarise_convergence_by_state_action(
    results_df: pd.DataFrame, min_visits: int = 3
) -> pd.DataFrame:
    """Fine-grained convergence check at the exact (state, strategy)
    level — finer than the paper's own Table 19, made possible since
    every episode's q_value_after is individually available here.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output of build_rl_results_dataframe().
    min_visits : int, default 3
        Only report (state, strategy) pairs visited at least this
        many times — pairs visited once or twice can't meaningfully
        show a convergence trend.

    Returns
    -------
    pd.DataFrame
        One row per qualifying (state, strategy) pair, columns:
        state, strategy, visits, first_q, final_q, total_change.
    """
    rows = []
    for (state_summary, strategy), group in results_df.groupby(["state_summary", "selected_strategy"]):
        group_sorted = group.sort_values("episode_id")
        q_sequence = group_sorted["q_value_after"].to_numpy()
        if len(q_sequence) < min_visits:
            continue
        rows.append({
            "state": state_summary,
            "strategy": strategy,
            "visits": len(q_sequence),
            "first_q": round(q_sequence[0], 4),
            "final_q": round(q_sequence[-1], 4),
            "total_change": round(q_sequence[-1] - q_sequence[0], 4),
        })
    return pd.DataFrame(rows).sort_values("visits", ascending=False).reset_index(drop=True)

def compare_rl_vs_baseline(
    rl_results: list[EpisodeResult],
    baseline_results: list[EpisodeResult],
) -> dict[str, object]:
    """Run the overall RL-vs-baseline comparison: descriptive stats
    plus a Mann-Whitney U test on reward distributions.

    Parameters
    ----------
    rl_results : list[EpisodeResult]
        Results from the RL routing condition.
    baseline_results : list[EpisodeResult]
        Results from the heuristic baseline condition.

    Returns
    -------
    dict[str, object]
        Keys: rl_mean, rl_std, rl_cumulative, baseline_mean,
        baseline_std, baseline_cumulative, u_statistic, p_value,
        significant (bool, p < 0.05).
    """
    rl_rewards = np.array([r.reward for r in rl_results])
    baseline_rewards = np.array([r.reward for r in baseline_results])

    u_statistic, p_value = mannwhitneyu(
        rl_rewards, baseline_rewards, alternative="two-sided"
    )

    return {
        "rl_mean": round(float(rl_rewards.mean()), 4),
        "rl_std": round(float(rl_rewards.std()), 4),
        "rl_cumulative": round(float(rl_rewards.sum()), 4),
        "baseline_mean": round(float(baseline_rewards.mean()), 4),
        "baseline_std": round(float(baseline_rewards.std()), 4),
        "baseline_cumulative": round(float(baseline_rewards.sum()), 4),
        "u_statistic": round(float(u_statistic), 2),
        "p_value": round(float(p_value), 6),
        "significant": bool(p_value < 0.05),
    }

def compare_rl_vs_baseline_by_learner_type(
    rl_results: list[EpisodeResult],
    baseline_results: list[EpisodeResult],
) -> pd.DataFrame:
    """Run the same comparison as compare_rl_vs_baseline(), broken
    down per learner type — the SEN-specific angle ELA Tutor's own
    comparison (undifferentiated by learner) does not attempt.

    Parameters
    ----------
    rl_results : list[EpisodeResult]
        The RL run.
    baseline_results : list[EpisodeResult]
        The baseline run.

    Returns
    -------
    pd.DataFrame
        One row per learner type, columns: learner_type, rl_mean,
        baseline_mean, difference, u_statistic, p_value, significant.
    """
    rl_df = build_rl_results_dataframe(rl_results)
    baseline_df = build_rl_results_dataframe(baseline_results)

    rows = []
    for learner_type in ("asd", "dyslexia", "adhd"):
        rl_subset = rl_df.loc[rl_df["learner_type"] == learner_type, "reward"].to_numpy()
        baseline_subset = baseline_df.loc[baseline_df["learner_type"] == learner_type, "reward"].to_numpy()

        u_stat, p_val = mannwhitneyu(rl_subset, baseline_subset, alternative="two-sided")

        rows.append({
            "learner_type": learner_type,
            "n_rl": len(rl_subset),
            "n_baseline": len(baseline_subset),
            "rl_mean": round(float(rl_subset.mean()), 4),
            "baseline_mean": round(float(baseline_subset.mean()), 4),
            "difference": round(float(rl_subset.mean() - baseline_subset.mean()), 4),
            "u_statistic": round(float(u_stat), 2),
            "p_value": round(float(p_val), 6),
            "significant": bool(p_val < 0.05),
        })

    return pd.DataFrame(rows)

def build_reward_components_dataframe(results: list[EpisodeResult]) -> pd.DataFrame:
    """Expand each EpisodeResult's reward_components dict into
    individual columns, alongside learner_type and overall reward.

    Parameters
    ----------
    results : list[EpisodeResult]
        Episode results from a simulation run.

    Returns
    -------
    pd.DataFrame
        One row per episode, columns: learner_type, reward, plus one
        column per reward component (learning_gain, cognitive_load,
        scaffolding, zpd, engagement, sen_compliance).
    """
    rows = []
    for r in results:
        row = {"episode_id": r.episode_id, "learner_type": r.learner_type, "reward": r.reward}
        row.update(r.reward_components)
        rows.append(row)
    return pd.DataFrame(rows)

def summarise_by_learner_type(components_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and std for overall reward and every component,
    grouped by learner type.

    Parameters
    ----------
    components_df : pd.DataFrame
        Output of build_reward_components_dataframe().

    Returns
    -------
    pd.DataFrame
        One row per learner type, columns: learner_type, then
        mean/std pairs for reward and each of the six components.
    """
    metric_columns = ["reward", "learning_gain", "cognitive_load",
                       "scaffolding", "zpd", "engagement", "sen_compliance"]

    summary = components_df.groupby("learner_type")[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.round(4).reset_index()

def run_kruskal_wallis_by_learner_type(components_df: pd.DataFrame) -> pd.DataFrame:
    """Run a Kruskal-Wallis test for overall reward and each of the
    six reward components, testing whether ASD/Dyslexia/ADHD groups
    differ significantly.

    Parameters
    ----------
    components_df : pd.DataFrame
        Output of build_reward_components_dataframe().

    Returns
    -------
    pd.DataFrame
        One row per metric, columns: metric, h_statistic, p_value,
        significant.
    """
    metric_columns = ["reward", "learning_gain", "cognitive_load",
                       "scaffolding", "zpd", "engagement", "sen_compliance"]

    groups = {
        learner_type: components_df.loc[components_df["learner_type"] == learner_type]
        for learner_type in ("asd", "dyslexia", "adhd")
    }

    rows = []
    for metric in metric_columns:
        h_stat, p_val = kruskal(
            groups["asd"][metric], groups["dyslexia"][metric], groups["adhd"][metric]
        )
        rows.append({
            "metric": metric,
            "h_statistic": round(float(h_stat), 4),
            "p_value": round(float(p_val), 6),
            "significant": bool(p_val < 0.05),
        })

    return pd.DataFrame(rows)

_SEN_SPECIALIZED_STRATEGIES = {
    TutoringStrategy.ASD_SPECIALIZED.value,
    TutoringStrategy.DYSLEXIA_SPECIALIZED.value,
    TutoringStrategy.ADHD_SPECIALIZED.value,
}

def build_sen_compliance_dataframe(results: list[EpisodeResult]) -> pd.DataFrame:
    """Build a dataframe of sen_compliance scores with learner type,
    strategy, and specialization-flag columns.

    Parameters
    ----------
    results : list[EpisodeResult]
        Episode results from a simulation run.

    Returns
    -------
    pd.DataFrame
        One row per episode: learner_type, selected_strategy,
        used_sen_specialized_agent (bool), sen_compliance.
    """
    rows = []
    for r in results:
        rows.append({
            "episode_id": r.episode_id,
            "learner_type": r.learner_type,
            "selected_strategy": r.selected_strategy.value,
            "used_sen_specialized_agent": r.selected_strategy.value in _SEN_SPECIALIZED_STRATEGIES,
            "sen_compliance": r.reward_components["sen_compliance"],
        })
    return pd.DataFrame(rows)

def summarise_sen_compliance(compliance_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Compute mean sen_compliance and compliance rate, by learner type.

    Parameters
    ----------
    compliance_df : pd.DataFrame
        Output of build_sen_compliance_dataframe().
    threshold : float
        Minimum sen_compliance score counted as "compliant" for the
        rate calculation.

    Returns
    -------
    pd.DataFrame
        One row per learner type: learner_type, n, mean_compliance,
        compliance_rate_pct.
    """
    rows = []
    for learner_type, group in compliance_df.groupby("learner_type"):
        rows.append({
            "learner_type": learner_type,
            "n": len(group),
            "mean_compliance": round(group["sen_compliance"].mean(), 4),
            "compliance_rate_pct": round((group["sen_compliance"] >= threshold).mean() * 100, 1),
        })
    return pd.DataFrame(rows)

def compare_specialized_vs_generic_compliance(compliance_df: pd.DataFrame) -> dict[str, object]:
    """Compare sen_compliance between episodes in which the router
    selected a SEN-specialised agent versus a generic agent, via
    Mann-Whitney U. This is a descriptive, within-run comparison: the
    router chose each agent from the episode's state, so the two groups
    are not randomised and the comparison is confounded. The controlled
    test of specialisation is Experiment E1.

    Parameters
    ----------
    compliance_df : pd.DataFrame
        Output of build_sen_compliance_dataframe().

    Returns
    -------
    dict[str, object]
        n_specialized, n_generic, specialized_mean, generic_mean,
        u_statistic, p_value, significant.
    """
    specialized = compliance_df.loc[compliance_df["used_sen_specialized_agent"], "sen_compliance"]
    generic = compliance_df.loc[~compliance_df["used_sen_specialized_agent"], "sen_compliance"]

    if len(specialized) < 2 or len(generic) < 2:
        return {
            "n_specialized": len(specialized), "n_generic": len(generic),
            "specialized_mean": round(specialized.mean(), 4) if len(specialized) else None,
            "generic_mean": round(generic.mean(), 4) if len(generic) else None,
            "u_statistic": None, "p_value": None, "significant": None,
            "note": "Insufficient sample in one group for a valid test.",
        }

    u_stat, p_val = mannwhitneyu(specialized, generic, alternative="two-sided")
    return {
        "n_specialized": len(specialized),
        "n_generic": len(generic),
        "specialized_mean": round(float(specialized.mean()), 4),
        "generic_mean": round(float(generic.mean()), 4),
        "u_statistic": round(float(u_stat), 2),
        "p_value": round(float(p_val), 6),
        "significant": bool(p_val < 0.05),
    }

_LEARNER_TYPE_TO_CORRECT_STRATEGY: dict[str, str] = {
    "asd": TutoringStrategy.ASD_SPECIALIZED.value,
    "dyslexia": TutoringStrategy.DYSLEXIA_SPECIALIZED.value,
    "adhd": TutoringStrategy.ADHD_SPECIALIZED.value,
}

def build_selection_confusion_matrix(results: list[EpisodeResult]) -> pd.DataFrame:
    """Build a learner_type x selected_strategy confusion matrix.

    Parameters
    ----------
    results : list[EpisodeResult]
        Episode results from a simulation run.

    Returns
    -------
    pd.DataFrame
        Cross-tabulation: rows are learner_type, columns are every
        TutoringStrategy value, cells are episode counts (0 where a
        combination never occurred).
    """
    df = pd.DataFrame([
        {"learner_type": r.learner_type, "selected_strategy": r.selected_strategy.value}
        for r in results
    ])
    all_strategies = [s.value for s in TutoringStrategy]
    confusion = pd.crosstab(df["learner_type"], df["selected_strategy"])
    confusion = confusion.reindex(columns=all_strategies, fill_value=0)
    return confusion

def compute_sen_match_accuracy(results: list[EpisodeResult]) -> pd.DataFrame:
    """For episodes where a SEN-specialised strategy was selected,
    compute what fraction correctly matched the learner's own type.

    Parameters
    ----------
    results : list[EpisodeResult]
        Episode results from a simulation run.

    Returns
    -------
    pd.DataFrame
        One row per learner type: learner_type, n_sen_selected,
        n_sen_total_episodes, sen_selection_rate_pct,
        n_correct_match, match_accuracy_pct.
    """
    df = pd.DataFrame([
        {"learner_type": r.learner_type, "selected_strategy": r.selected_strategy.value}
        for r in results
    ])
    sen_strategy_values = set(_LEARNER_TYPE_TO_CORRECT_STRATEGY.values())

    rows = []
    for learner_type in ("asd", "dyslexia", "adhd"):
        subset = df.loc[df["learner_type"] == learner_type]
        sen_selected = subset.loc[subset["selected_strategy"].isin(sen_strategy_values)]
        correct_strategy = _LEARNER_TYPE_TO_CORRECT_STRATEGY[learner_type]
        n_correct = (sen_selected["selected_strategy"] == correct_strategy).sum()

        rows.append({
            "learner_type": learner_type,
            "n_total_episodes": len(subset),
            "n_sen_strategy_selected": len(sen_selected),
            "sen_selection_rate_pct": round(len(sen_selected) / len(subset) * 100, 1) if len(subset) else 0.0,
            "n_correct_match": int(n_correct),
            "match_accuracy_pct": round(n_correct / len(sen_selected) * 100, 1) if len(sen_selected) else None,
        })

    return pd.DataFrame(rows)

def add_rolling_average(results_df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Add a rolling-average reward column, sorted by episode_id.

    Parameters
    ----------
    results_df : pd.DataFrame
        Must contain 'episode_id' and 'reward' columns.
    window : int, default 10
        Rolling window size. min_periods=1 ensures the first few
        episodes still get a (partial-window) rolling value rather
        than showing as NaN and creating a visual gap at the start
        of the plot.

    Returns
    -------
    pd.DataFrame
        The input dataframe, sorted by episode_id, with a new
        'rolling_reward' column appended.
    """
    sorted_df = results_df.sort_values("episode_id").reset_index(drop=True)
    sorted_df["rolling_reward"] = sorted_df["reward"].rolling(window=window, min_periods=1).mean()
    return sorted_df

def build_q_value_matrix(
    q_table: QLearningTable,
    states: list[TutoringState],
    actions: tuple[TutoringStrategy, ...],
) -> tuple[np.ndarray, list[str]]:
    """Build a 2D array of Q-values, states x actions, plus row labels.

    Parameters
    ----------
    q_table : QLearningTable
        The table to read from.
    states : list[TutoringState]
        States to include as rows, in the desired display order.
    actions : tuple[TutoringStrategy, ...]
        Actions to include as columns, in ACTION_SPACE's order.

    Returns
    -------
    tuple[np.ndarray, list[str]]
        (matrix, row_labels) — matrix has shape (len(states), len(actions)).
    """
    matrix = np.zeros((len(states), len(actions)))
    for i, state in enumerate(states):
        for j, action in enumerate(actions):
            matrix[i, j] = q_table.get_q_value(state, action)

    row_labels = [state.summary() for state in states]
    return matrix, row_labels

def export_dataframe(df: pd.DataFrame, filename: str) -> "Path":
    """Save a DataFrame to PATHS['outputs'] and return the full path.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe to export.
    filename : str
        Filename within PATHS['outputs'].

    Returns
    -------
    Path
        Full path the file was written to.
    """
    output_path = PATHS["outputs"] / filename
    df.to_csv(output_path, index=False)
    return output_path


# ==========================================================================
# SECTION: RUNTIME-DERIVED CONSTANTS
# Built from the runtime singletons, so they cannot be evaluated at
# import time. bootstrap() calls _init_derived_state() once the
# objects they read actually exist.
# ==========================================================================

_all_profiles_for_sweep = None


def _init_derived_state() -> None:
    """Populate constants derived from bootstrap()-created objects."""
    global _all_profiles_for_sweep

    _all_profiles_for_sweep = {
        "ASD": ASD_PROFILE,
        "Dyslexia": DYSLEXIA_PROFILE,
        "ADHD": ADHD_PROFILE,
    }


# ==========================================================================
# SECTION: CHECKPOINT RESUME GUARD
# Lets the simulation notebook skip an expensive LLM run when its result is
# already saved, and lets it refuse to overwrite a complete checkpoint with a
# truncated one. See Notebook 2.
# ==========================================================================

def checkpoint_is_complete(name: str, expected_episodes: int | None = None) -> bool:
    """Return True if a checkpoint exists and already holds a full run.

    Used by Notebook 2 to decide whether it can load a saved Phase 10 result
    instead of re-calling the LLM. Handles both Phase 10 checkpoint shapes:
    a plain list of EpisodeResult, or the noise-condition dict that wraps an
    'episode_log' DataFrame.

    Parameters
    ----------
    name : str
        Checkpoint name, e.g. "rl_run_results".
    expected_episodes : int, optional
        If given, the checkpoint must contain at least this many episodes to
        count as complete. If None, mere existence is enough.

    Returns
    -------
    bool
    """
    try:
        obj = load_checkpoint(name)
    except FileNotFoundError:
        return False
    if expected_episodes is None:
        return True
    try:
        n = len(obj["episode_log"]) if isinstance(obj, dict) and "episode_log" in obj else len(obj)
    except TypeError:
        return True  # unsized payload — treat existence as complete
    return n >= expected_episodes

# ==========================================================================
# SECTION: BOOTSTRAP
# The notebooks instantiate runtime state by calling this, rather than the
# module baking singletons in at import time.
# ==========================================================================

def bootstrap(
    *,
    with_llm_client: bool = True,
    with_directories: bool = True,
    seed: int | None = None,
    verbose: bool = True,
) -> dict:
    """Create every runtime singleton and return them as a dict.

    Replaces the side effects that used to happen implicitly by running
    notebook cells 0-52 top to bottom. Everything here is cheap and
    LLM-free except the LLM client construction, which only reads the API
    key from the environment — it makes no network call.

    Parameters
    ----------
    with_llm_client : bool
        Build the LLM client. Set False for offline work (evaluation-only
        notebooks that read results from checkpoints and never call an LLM).
    with_directories : bool
        Create the project directory tree on disk.
    seed : int, optional
        Seed to apply. Defaults to GLOBAL_SEED.
    verbose : bool
        Print a short summary of what was created.

    Returns
    -------
    dict
        Name -> object, suitable for `globals().update(...)` in a notebook so
        the same names are available unqualified at notebook level.

    Notes
    -----
    Assigns the module-level globals as well as returning them. Both matter:
    the notebook copy is for interactive use, the module copy is what
    functions defined in this module resolve against at call time.
    """
    global groq_client, INTERACTION_LOGGER, PROMPT_BUILDER
    global ASD_PROFILE, DYSLEXIA_PROFILE, ADHD_PROFILE
    global AGENT_REGISTRY, INTELLIGENT_ROUTER, Q_TABLE

    set_all_seeds(GLOBAL_SEED if seed is None else seed)

    if with_directories:
        setup_project_directories(PATHS)

    configure_pandas_display()
    configure_matplotlib_defaults()
    configure_warning_filters()

    if with_llm_client:
        groq_client = OpenAI(base_url=get_llm_base_url(), api_key=get_llm_api_key())

    INTERACTION_LOGGER = InteractionLogger()
    PROMPT_BUILDER = PromptBuilder()

    ASD_PROFILE = create_asd_profile()
    DYSLEXIA_PROFILE = create_dyslexia_profile()
    ADHD_PROFILE = create_adhd_profile()

    AGENT_REGISTRY = build_agent_registry()
    INTELLIGENT_ROUTER = IntelligentRouter()

    Q_TABLE = QLearningTable()
    Q_TABLE.initialise_all_entries(enumerate_all_states(), ACTION_SPACE)

    # Constants derived from the objects just created (see the
    # RUNTIME-DERIVED CONSTANTS section).
    _init_derived_state()

    created = {
        "PROJECT_META": PROJECT_META,
        "PATHS": PATHS,
        "GLOBAL_SEED": GLOBAL_SEED,
        "LLM_CONFIG": LLM_CONFIG,
        "REWARD_CONFIG": REWARD_CONFIG,
        "ACTION_SPACE": ACTION_SPACE,
        "MIN_VISITS_FOR_CONFIDENCE": MIN_VISITS_FOR_CONFIDENCE,
        "CHECKPOINT_DIR": CHECKPOINT_DIR,
        "groq_client": groq_client,
        "INTERACTION_LOGGER": INTERACTION_LOGGER,
        "PROMPT_BUILDER": PROMPT_BUILDER,
        "ASD_PROFILE": ASD_PROFILE,
        "DYSLEXIA_PROFILE": DYSLEXIA_PROFILE,
        "ADHD_PROFILE": ADHD_PROFILE,
        "AGENT_REGISTRY": AGENT_REGISTRY,
        "INTELLIGENT_ROUTER": INTELLIGENT_ROUTER,
        "Q_TABLE": Q_TABLE,
    }

    if verbose:
        print("sen_pipeline.bootstrap() — runtime state created")
        print(f"  seed                : {GLOBAL_SEED if seed is None else seed}")
        print(f"  LLM client          : "
              f"{'ready' if groq_client is not None else 'skipped (offline mode)'}")
        print(f"  agents in registry  : {len(AGENT_REGISTRY)}")
        print(f"  Q-table entries     : {len(enumerate_all_states()) * len(ACTION_SPACE)}")
        print(f"  logger records      : {len(INTERACTION_LOGGER)}")
        try:
            _ckpt_display = CHECKPOINT_DIR.relative_to(PROJECT_ROOT)
        except ValueError:
            _ckpt_display = CHECKPOINT_DIR
        print(f"  checkpoint dir      : {_ckpt_display}")

    return created


def set_runtime(**objects) -> None:
    """Point the module's runtime singletons at existing objects.

    Use when a notebook restores state from a checkpoint rather than building
    it fresh — e.g. `set_runtime(Q_TABLE=load_checkpoint("rl_run_q_table"))`
    after a kernel restart, so functions in this module see the restored
    table rather than the empty one bootstrap() made.
    """
    for name, value in objects.items():
        if name not in globals():
            raise KeyError(f"sen_pipeline has no runtime slot named {name!r}.")
        globals()[name] = value
