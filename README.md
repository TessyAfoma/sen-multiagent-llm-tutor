# Design and Component-Level Evaluation of a Multi-Agent LLM Tutor with Reinforcement-Learning Routing for Learners with Special Educational Needs

Code, stored model outputs and analyses for the paper of the same title. The system combines
four generalist tutoring agents with three SEN-specialist agents (autism, dyslexia, ADHD), a
confidence-gated reinforcement-learning router that falls back to a learner-aware heuristic,
and a six-component reward grounded in educational theory. Each component is evaluated by
controlled ablation in a seeded simulation of 90 parameterised learners. All learners are
simulated; no human-participant data are involved.

## Repository structure

| Path | Contents |
|---|---|
| `sen_pipeline.py` | Shared implementation: configuration, LLM interface, theory measures, learner profiles, prompts, agents, ethical validator, reward, state and routing, value updates, simulation and evaluation helpers. |
| `01`–`06` notebooks | Original single-profile study: agents (01), routing and simulation runs (02), evaluation (03), component ablations E1/E3/E4 (04), scale sensitivity (05), outcome manipulation check (06). |
| `07_r3_saturation.ipynb`, `r3_saturation.py`, `run_r3_online.py` | Learner-model saturation diagnosis and the three sensitivity configurations; E3/E4 re-run under them. |
| `08_r4_population.ipynb`, `r4_population.py`, `run_r4_online.py` | 90-learner population (30 per SEN type); E1, E2 and E4 at population level. |
| `r1r2_routing.py`, `run_r1r2_online.py` | Alternative routing policies (ε-greedy, UCB1, Thompson, LinUCB, multi-step TD). |
| `09_r6_overlap.ipynb` | Prompt–metric overlap analysis of E1. |
| `10_r5_reward_sensitivity.ipynb` | Reward-weight sensitivity analysis. |
| `fit_bkt_assistments.py` | Bayesian Knowledge Tracing fit to ASSISTments 2012–2013 (source of the calibrated learning rate). |
| `calibrated_learner.py`, `check_calibrated_learner.py` | Data-calibrated learner and its behavioural checks. |
| `fill_response_cache.py`, `build_label_cache.py` | Generate the stored model responses and query labels (API calls). |
| `run_calibrated_offline.py`, `run_calibrated_corrected.py` | Registered and exploration-corrected E2/E4, replaying stored responses (no API calls). |
| `summarise_calibrated.py`, `pooled_calibrated.py`, `reproduce_calibrated.sh` | Summary tables for Section 3.5 / Table 8. |
| `plot_e1_population.py` | Figure 3. |
| `run_e2_scaled.py` | Extended (1,050-episode, gate 3) routing run analysed in notebook 05; needs API access. |
| `outputs/checkpoints/` | Saved runs, trained policies and stored model responses (see below). |
| `outputs/*.csv`, `outputs/calibrated/`, `outputs/calibration/` | Result tables. |
| `figures/` | Figures. |

File names prefixed `r1`–`r6` refer to the robustness analyses added in revision: R1/R2 alternative
routing policies, R3 learner saturation, R4 learner population, R5 reward-weight sensitivity and
R6 prompt–metric overlap.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
cp .env.example .env        # set OPENROUTER_API_KEY only if you will make new model calls
```

The backend is OpenRouter with `meta-llama/llama-3.1-8b-instruct` at temperature 0.7. The API key is
read from the environment and is never stored in code or notebooks.

## Which steps need the language model

Generating tutor responses requires API calls and, because sampling is stochastic and hosted models
change, cannot reproduce the exact text. Every analysis in the paper except the sevenfold training
budget (§3.4) can instead be reproduced **offline** from the stored outputs in `outputs/checkpoints/`:

- `r1r2_response_cache.pkl` — one validated response for every learner × query × agent
  (90 × 22 × 7 = 13,860), used by the Section 3.5 analyses.
- `r1r2_response_cache_rep2.pkl` — a second, independent response set for the ten-query bank
  (6,300), used to measure sampling variability.
- `r1r2_response_cache.pre_gapfill_backup.pkl` — the 2,993 responses cached during the original
  routing runs, before the grid was completed; notebooks 09 and 10 use this file.
- `query_label_cache.pkl` — query-intent and sentiment labels (draw 0 is used; draws 1–4 are
  robustness checks).
- The remaining `.pkl` files are the checkpointed runs, trained policies and per-learner evaluations.

The 1,050-episode checkpoints behind the sevenfold-budget result (§3.4) were not retained; notebook 05
keeps the recorded outputs, and `run_e2_scaled.py` regenerates the run with API access.

Scripts and notebooks that load a completed checkpoint make no API calls; pass `--no-llm` to the
`run_*_online.py` scripts to rebuild their result tables from checkpoints only.

## Reproducing the paper

| Paper item | Command / notebook | Output |
|---|---|---|
| Figure 1 | — (diagram) | `figures/fig_pipeline.svg` |
| §3.1 E2, Table 5 (E1), Table 7 (E4, population) | `python run_r4_online.py --no-llm` | `outputs/r4_online_results.csv` |
| Figure 2, coverage (17/27 states, 9/189 pairs), reward-noise check | notebook 03 | `figures/reward_trajectory.png` |
| Table 4 (alternative routing policies) | `python run_r1r2_online.py --no-llm` | `outputs/r1r2_online_results.csv` |
| Figure 3 | `python plot_e1_population.py` | `figures/fig_E1_population.png` |
| Table 6, Figure 4 (prompt–metric overlap) | notebook 09 | `figures/r6_overlap_decomposition.png` |
| Manipulation check (§3.3) | notebook 06 | notebook output |
| Figure 5, saturation rates (§2.6.1) | notebook 07; population check in notebook 08 | `figures/r3_confidence_trajectories.png` |
| E4 held-out under each configuration (§3.3), E3 sweep (§3.4) | `python run_r3_online.py --no-llm`; notebook 04 | `outputs/r3_online_results.csv`, `figures/fig_E4_two_stage.png` (Figure 6) |
| Figure 7, weight sensitivity | notebook 10 | `figures/r5_reward_sensitivity.png` |
| Sevenfold training budget (§3.4) | `run_e2_scaled.py` (API), notebook 05 | recorded notebook output |
| Learning rate (§2.6.2) | `python fit_bkt_assistments.py --csv <path to ASSISTments CSV>` | `outputs/calibration/bkt_fit.csv` |
| Calibrated-learner behaviour (§2.6.2) | `python check_calibrated_learner.py` | printed |
| Table 8, Section 3.5 | `bash reproduce_calibrated.sh` | `outputs/calibrated/TABLE8_pooled.csv`, `SUMMARY_step3.csv` |

Seeds: the main experiments use global seed 42; the Section 3.5 analyses use seeds 42–46.

## External data

The learning-rate fit uses the ASSISTments 2012–2013 school data with affect
(`2012-2013-data-with-predictions-4-final.csv`, about 2.9 GB), which is not redistributed here.
Download it from the ASSISTments data site
(https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect) and observe
its data-use conditions. The fit uses the first one million rows, binary correctness, rows with a
skill label, and student–skill sequences of at least two attempts ordered by `start_time`
(91,183 sequences, 186 skills).

## Licence and citation

Code is released under the MIT licence (see `LICENSE`); use of the language-model API is subject to
its provider's terms. Please cite the paper if you use this repository.
