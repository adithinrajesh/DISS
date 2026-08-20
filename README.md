Northstar

Northstar is a stateful, retrieval-augmented investment committee simulation developed for an MSc Applied AI dissertation.

The system evaluates a junior equity-research analyst's investment thesis through a multi-turn committee simulation with retrieved filing evidence, deterministic state and issue tracking, structured LLM assessment, deterministic numerical verification, and an auxiliary financial-distress model.

Research scope

The evaluation measures system behaviour rather than learner outcomes. There is no human study.

The primary research question is:

How effectively can a stateful, RAG-grounded LLM system generate adaptive, evidence-supported questioning and feedback in a multi-turn investment committee simulation?

The supervised ML component is auxiliary. It predicts one-year financial distress on V4FinBench and does not predict investment returns or determine the investment recommendation.

Python and installation

Python 3.11 or newer is required.

Create and activate a virtual environment, then install the project and all components used by the prototype and evaluation:

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,ml,llm,ui,evaluation]"

Environment configuration

Copy .env.example to .env and fill in local values:

Copy-Item .env.example .env

Required for SEC-facing workflows:

SEC_USER_AGENT=<name and contact email>

Required for LLM-backed simulation/evaluation:

OPENAI_API_KEY=
OPENAI_MODEL=gpt-5-mini
OPENAI_TIMEOUT_SECONDS=60
OPENAI_MAX_RETRIES=2
OPENAI_LOG_PATH=evaluation/logs/openai_calls.jsonl

.env is ignored by Git. Never commit API keys or other secrets.

Core case and data paths

The main fictionalised case is:

data/cases/microsoft_fy2025.yaml

Structured financial facts:

data/processed/financial_facts/northstar_fy2025.json

Dense-index manifests:

data/manifests/

The case is derived from public Microsoft FY2025 filing information with SEC/XBRL provenance retained in the project data pipeline.

Large/raw data are intentionally excluded from Git where configured in .gitignore.

Run the Streamlit prototype

From the repository root:

streamlit run .\streamlit_app.py

If the package has not been installed in editable mode, set the source path first:

$env:PYTHONPATH = "$PWD\src"
streamlit run .\streamlit_app.py

Run the committee CLI

$env:PYTHONPATH = "$PWD\src"
python .\scripts\run_committee_cli.py

Evaluation

A/B/C/D ablation

Conditions:

A: LLM-only

B: Stateless RAG

C: Stateful RAG

D: Stateful RAG plus deterministic numerical verification

Run the scripted ablation:

$env:PYTHONPATH = "$PWD\src"
python .\evaluation\scripts\run_ablation.py --condition all --profile all --repeats 1

Aggregate stored runs:

python .\evaluation\scripts\aggregate_ablation.py

The completed evaluation contains a balanced 28-run primary ablation plus selected repeated robustness trials. Primary ablation summaries and robustness summaries are kept separate so repeated profiles do not distort the balanced A/B/C/D comparison.

Controlled policy/state evaluation

python .\evaluation\scripts\evaluate_policy.py

Fixtures:

evaluation/experiments/policy_cases.yaml

Grounding analysis

python .\evaluation\scripts\analyze_grounding.py

Controlled numerical verification

python .\evaluation\scripts\evaluate_numerical.py

Fixtures:

evaluation/experiments/numerical_cases.yaml

Robustness, retrieval, efficiency and failure analysis

python .\evaluation\scripts\analyze_remaining_results.py

Final tables and figures

python .\evaluation\scripts\package_final_tables.py
python .\evaluation\scripts\generate_figures.py

Main generated outputs are stored under:

evaluation/results/
evaluation/tables/
evaluation/figures/

Generated evaluation results are reproducible artefacts and may be excluded from Git depending on the repository policy.

Retrieval evaluation limitation

The existing Dense/BM25/Hybrid retrieval comparison uses 10 Northstar development queries. It is a development comparison, not an unbiased final benchmark.

ML evaluation

The auxiliary supervised model uses V4FinBench for one-year-ahead financial distress prediction.

Existing evaluation includes:

Logistic Regression baseline

XGBoost

grouped five-fold evaluation

probability calibration

SHAP global feature importance

Northstar worked example

SHAP values are predictive explanations, not causal effects.

Reproducibility audit

Run:

python .\evaluation\scripts\reproducibility_audit.py

The report is saved to:

evaluation/results/reproducibility/

Tests and linting

ruff check .
pytest -v

Final prototype validation

Use:

evaluation/checklists/final_validation_checklist.md

for the final end-to-end sanity session and dissertation screenshot capture.

Secrets and Git hygiene

Do not commit:

.env

API keys

raw SEC dumps unless intentionally required

the large V4FinBench source file

unnecessary model binaries

repository ZIP backups

Before the final commit, inspect:

git status
git diff --cached
