# A Multi-Agent LLM Framework with Reinforcement-Learning Routing for Personalised Teaching of Learners with Special Educational Needs

Code and reproducible analyses for a multi-agent large-language-model tutoring system for
learners with special educational needs (SEN). The system combines four generalist tutoring
agents with three SEN-specialist agents (autism, dyslexia, ADHD), a confidence-gated
Q-learning router that falls back to a learner-aware heuristic, and a six-component,
theory-grounded reward (cognitive load, scaffolding, zone of proximal development, universal
design for learning, and self-determination theory). Each design choice is evaluated in a
seeded simulation through controlled component ablations.

## Repository structure

| Path | Description |
|---|---|
| `sen_pipeline.py` | Shared implementation: configuration, LLM interface, theory measures, learner profiles, prompts, agents, reward, state and routing, Q-learning, simulation, and evaluation helpers. |
| `01_foundations_and_agents.ipynb` | Configuration, educational-theory measures, SEN learner profiles, prompt construction, and the tutoring agents. |
| `02_router_rl_and_simulation.ipynb` | Reward function, learner-aware routing, the RL router, and the simulation runs that produce the result checkpoints. |
| `03_evaluation_and_experiments.ipynb` | Evaluation of the routing run and baseline, learner-type outcomes, figures. |
| `04_component_experiments.ipynb` | Component ablations: E1 (specialisation), E3 (reward-component sweep), E4 (reward grounding). |
| `05_scale_sensitivity_supplement_after_run.ipynb` | Scale-sensitivity analysis of the extended routing run. |
| `06_manipulation_check.ipynb` | Outcome-sensitivity manipulation check for the learning-gain measure. |
| `run_e2_scaled.py` | Resumable script for the extended (1,050-episode) routing run analysed in Notebook 5. |
| `outputs/checkpoints/` | Saved simulation results used by the analysis notebooks. |
| `figures/` | Figures produced by the notebooks. |
| `requirements.txt`, `.env.example` | Dependencies and environment template. |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then set OPENROUTER_API_KEY
```

The API key is read from the environment; it is never stored in the code or notebooks.

## Running the notebooks

- **Notebooks 1–2** make live LLM calls to build the system and generate the simulation
  checkpoints, and require `OPENROUTER_API_KEY`.
- **Notebooks 3, 4 and 6** run **offline** from the checkpoints in `outputs/checkpoints/`
  and need no API key.
- **Notebook 5** analyses the extended routing run; regenerate its checkpoints with
  `run_e2_scaled.py` if you wish to reproduce them from scratch.

## Model and configuration

Backend: OpenRouter, model `meta-llama/llama-3.1-8b-instruct`, temperature 0.7, global
seed 42. The identifiers `groq_client` and the `GROQ_API_KEY` fallback are retained in the
code for backward compatibility; the configured backend is OpenRouter.

## Analysis conventions

Each condition comprises three persistent simulated learners (one per SEN type), so
inferential comparisons are made at the learner level (E1, E2) or over independent held-out
sessions (E4); episode-level values are reported descriptively.

## Reproducibility

Control flow is seeded (seed 42). Because the language model runs at temperature 0.7,
generated text varies between runs, while the reported analyses are fully reproducible from
the included checkpoints.

## Data and code availability

All code and the simulation checkpoints required to reproduce the analyses are included in
this repository. No human-participant data are involved; all learners are simulated.

## License

Released under the MIT License — see `LICENSE`.

## Citation

Ahumaraeze, A. T. (2026). *A Multi-Agent LLM Framework with Reinforcement-Learning Routing
for Personalised Teaching of Learners with Special Educational Needs.*
