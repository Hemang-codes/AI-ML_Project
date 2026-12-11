# FinTech Career Agent (Mumbai)

A career planner for B.Com and BCA students who want to work in FinTech. A student gives their degree, CGPA, certifications and internship months. An AI agent then calls machine learning models and reference data to answer.

> **Note:** The models are trained on **simulated** student profiles, calibrated to published salary figures. Predictions are estimates and have not been validated against real graduate outcomes.

## What it does

- Predicts a likely entry role and fresher package (LPA)
- Shows the career path at year 0, 3 and 5
- Ranks certifications by estimated package gain
- Lists FinTech companies in Mumbai
- Gives certification details and market salary benchmarks

## How it works

| Part | Method |
|---|---|
| Package prediction | Gradient Boosting Regressor |
| Role prediction | Random Forest Classifier |
| Career path | Package model run at 0, 3 and 5 years of experience |
| Agent | LLM with tool calling (Groq, or local Ollama in the terminal) |
| Web app | Streamlit |

## Project structure

```
ML_Class_Project/
├── .streamlit/
│   ├── config.toml                  # light and dark themes
│   └── secrets.toml                 # API key (never commit)
├── data/
│   ├── certifications.csv
│   ├── fresher_salaries_mumbai.csv
│   ├── mumbai_fintech_companies_real.csv
│   └── simulated_training_data.csv  # generated
├── models/
│   └── career_models.joblib         # generated
├── agent.py                         # agent and its tools
├── app.py                           # web interface
├── fintech_career_predictor.py      # data simulation and ML models
├── fintech_analysis.png             # generated chart
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## Setup

You need [uv](https://docs.astral.sh/uv/) and the Python version listed in `pyproject.toml`.

```bash
uv sync
```

Create `.streamlit/secrets.toml`:

```toml
LLM_API_KEY = "your-groq-key"
# LLM_MODEL = "openai/gpt-oss-120b"   # optional
# SAVE_CHATS = true                   # local use only
```

Never turn on `SAVE_CHATS` in a deployed app, because all visitors would share one chat file.

## Run

```bash
uv run fintech_career_predictor.py --retrain   # train, evaluate, save chart
uv run streamlit run app.py                    # web app (needs an API key)
uv run agent.py                                # terminal chat
```

Without an API key, the terminal chat uses Ollama (`qwen2.5:7b`).

## Results (on simulated data)

| Metric | Value |
|---|---|
| Role accuracy | 0.835 |
| Package mean absolute error | 0.44 LPA |
| Package R² | 0.938 |

These show how well the models recover the rules used to generate the data, not how well they predict real hiring.

## Limitations

- Student records are simulated.
- Salary benchmarks come from Payscale and AmbitionBox. Some are all-India figures, not Mumbai-only.
- Company and certification details can go out of date.

## Future work

Collect anonymous survey data from recent graduates and test the models against it.
