# Northstar: Investment Committee Simulation

[![CI](https://github.com/adithinrajesh/DISS/actions/workflows/ci.yml/badge.svg)](https://github.com/adithinrajesh/DISS/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![Streamlit app](https://img.shields.io/badge/demo-Streamlit-FF4B4B)](https://northstar-simulation.streamlit.app/)

**A stateful, retrieval-augmented (RAG) investment committee simulation, built for an MSc Applied AI dissertation.**

**[▶ Try the live demo](https://northstar-simulation.streamlit.app/)**

*Hosted on Streamlit Community Cloud's free tier. If the app has been idle it may show a "wake up" button and take about 30 seconds to start.*

A junior equity-research analyst reads a case brief, records an initial investment view, and then defends it in front of a simulated senior portfolio manager. The committee asks adaptive follow-up questions that are grounded in evidence retrieved from a real 10-K filing. Numerical claims are checked deterministically against SEC XBRL facts, and the session ends with a revised recommendation and a structured debrief.

![Northstar case brief screen](docs/images/app_case_brief.jpg)

## Highlights

- **Hybrid retrieval:** dense embeddings (`BAAI/bge-small-en-v1.5`) combined with BM25 over chunked 10-K prose.
- **Stateful committee:** deterministic state and issue tracking decides what to probe next across a session of up to 7 questions.
- **Structured LLM assessment:** OpenAI structured outputs for question generation, answer assessment and numerical-claim extraction.
- **Deterministic numerical verification:** extracted figures are checked against structured XBRL financial facts.
- **Auxiliary ML model:** XGBoost one-year financial-distress model on V4FinBench, with calibration and SHAP explanations.
- **Controlled evaluation:** a four-condition A/B/C/D ablation, plus policy, grounding, numerical and robustness analyses.

**Tech stack:** Python · Streamlit · OpenAI API · sentence-transformers · NumPy · Pydantic · scikit-learn · XGBoost · SHAP · pytest

## Research scope

The evaluation measures system behaviour rather than learner outcomes. There is no human study.

**Primary research question:**

> How effectively can a stateful, RAG-grounded LLM system generate adaptive, evidence-supported questioning and feedback in a multi-turn investment committee simulation?

The supervised ML component is auxiliary. It predicts one-year financial distress on V4FinBench and does not predict investment returns or determine the investment recommendation.

## The case

The main case concerns **Northstar Technology Group**, a fictionalised company derived from public **Microsoft FY2025** filing information. SEC/XBRL provenance is kept in the data pipeline, which is why some file names still refer to Microsoft.

| Item | Path |
|---|---|
| Case specification | `data/cases/microsoft_fy2025.yaml` |
| Structured financial facts | `data/processed/financial_facts/northstar_fy2025.json` |
| Chunked filing prose | `data/processed/chunks/` |
| Dense-index embeddings | `data/processed/indexes/` |
| Dense-index manifests | `data/manifests/` |

Large and raw data are intentionally excluded from Git (see `.gitignore`). The small pre-built artefacts the app needs at runtime are included.

## Installation

Python 3.11 or newer is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,ml,llm,ui,evaluation]"
```

To install only what the Streamlit app needs (as used for hosting):

```powershell
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and fill in local values:

```powershell
Copy-Item .env.example .env
```

Required for SEC-facing workflows (the app also needs it to start):

```dotenv
SEC_USER_AGENT=<name and contact email>
```

Required for the LLM-backed simulation and evaluation:

```dotenv
OPENAI_API_KEY=
OPENAI_MODEL=gpt-5-mini
OPENAI_TIMEOUT_SECONDS=60
OPENAI_MAX_RETRIES=2
OPENAI_LOG_PATH=evaluation/logs/openai_calls.jsonl
```

`OPENAI_REASONING_EFFORT` defaults to `minimal`, the setting used in the dissertation evaluation with `gpt-5-mini`. OpenAI has since retired `gpt-5-mini`, and newer models reject `minimal`. To run the app today, use `OPENAI_MODEL=gpt-5.4-mini` with `OPENAI_REASONING_EFFORT=none`, or set `OPENAI_REASONING_EFFORT=off` for a non-reasoning model such as `gpt-4.1-mini`.

`.env` is ignored by Git. Never commit API keys or other secrets.

## Running

### Streamlit prototype

From the repository root:

```powershell
streamlit run .\streamlit_app.py
```

If the package has not been installed in editable mode, set the source path first:

```powershell
$env:PYTHONPATH = "$PWD\src"
streamlit run .\streamlit_app.py
```

### Committee CLI

```powershell
$env:PYTHONPATH = "$PWD\src"
python .\scripts\run_committee_cli.py
```

### Deploying to Streamlit Community Cloud

1. Create an app from this repository with `streamlit_app.py` as the entry point and Python 3.12.
2. Add `SEC_USER_AGENT`, `OPENAI_API_KEY`, `OPENAI_MODEL` and `OPENAI_REASONING_EFFORT` under the app's **Secrets** (currently `gpt-5.4-mini` and `none`).
3. `requirements.txt` installs CPU-only PyTorch so the build fits the free tier.

## Evaluation

### A/B/C/D ablation

| Condition | Description |
|---|---|
| A | LLM-only |
| B | Stateless RAG |
| C | Stateful RAG |
| D | Stateful RAG plus deterministic numerical verification |

![A/B/C/D ablation comparison](evaluation/figures/ablation_main_comparison.png)

Run the scripted ablation, then aggregate the stored runs:

```powershell
$env:PYTHONPATH = "$PWD\src"
python .\evaluation\scripts\run_ablation.py --condition all --profile all --repeats 1
python .\evaluation\scripts\aggregate_ablation.py
```

The completed evaluation contains a balanced 28-run primary ablation plus selected repeated robustness trials. Primary ablation summaries and robustness summaries are kept separate so repeated profiles do not distort the balanced A/B/C/D comparison. The summary table is in `evaluation/tables/ablation_main_summary.md`.

### Other analyses

| Analysis | Command | Fixtures |
|---|---|---|
| Controlled policy/state evaluation | `python .\evaluation\scripts\evaluate_policy.py` | `evaluation/experiments/policy_cases.yaml` |
| Grounding analysis | `python .\evaluation\scripts\analyze_grounding.py` | |
| Controlled numerical verification | `python .\evaluation\scripts\evaluate_numerical.py` | `evaluation/experiments/numerical_cases.yaml` |
| Robustness, retrieval, efficiency and failure analysis | `python .\evaluation\scripts\analyze_remaining_results.py` | |

### Final tables and figures

```powershell
python .\evaluation\scripts\package_final_tables.py
python .\evaluation\scripts\generate_figures.py
```

Outputs are written to `evaluation/results/`, `evaluation/tables/` and `evaluation/figures/`. Generated results are reproducible artefacts; raw run outputs under `evaluation/results/` are not committed.

### Retrieval evaluation limitation

The Dense/BM25/Hybrid retrieval comparison uses 10 Northstar development queries. It is a development comparison, not an unbiased final benchmark.

### ML evaluation

The auxiliary supervised model uses V4FinBench for one-year-ahead financial distress prediction. The evaluation includes:

- Logistic Regression baseline
- XGBoost
- Grouped five-fold evaluation
- Probability calibration
- SHAP global feature importance
- Northstar worked example

SHAP values are predictive explanations, not causal effects.

### Reproducibility audit

```powershell
python .\evaluation\scripts\reproducibility_audit.py
```

The report is saved to `evaluation/results/reproducibility/`.

## Tests and linting

```powershell
ruff check .
pytest -v
```

## Repository layout

```text
streamlit_app.py        Streamlit entry point
UI/                     Streamlit UI shell, stages and styles
src/investment_sim/     Core package: retrieval, LLM, financials, simulation, ML
scripts/                Data pipeline, index building and experiment scripts
evaluation/             Ablation configs, experiment fixtures, scripts, tables and figures
data/                   Case spec, gold annotations, manifests and runtime artefacts
tests/                  Unit tests
```

## Secrets and Git hygiene

Do not commit:

- `.env`
- API keys
- Raw SEC dumps unless intentionally required
- The large V4FinBench source file
- Unnecessary model binaries
- Repository ZIP backups

Before committing, inspect:

```powershell
git status
git diff --cached
```
