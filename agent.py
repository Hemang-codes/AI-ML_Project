"""
FinTech Career Agent  (Agentic AI on top of the ML models)

The LLM is the "brain": it chats with the student, decides WHICH tool to call
and WHEN, reads the results, and keeps going until it can give a final answer.
The ML models from fintech_career_predictor.py are the agent's "tools".

Works with any OpenAI-compatible LLM server. Default = Ollama (free, local):
    1. Install Ollama from https://ollama.com
    2. ollama pull qwen2.5:7b        (or llama3.1:8b; must support tool calling)
    3. uv add openai
    4. uv run agent.py

To use a cloud model instead, set environment variables, e.g.:
    LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
"""

import json
import os

import pandas as pd
from openai import OpenAI
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor

from fintech_career_predictor import (
    CERTS, CAREER_LADDER, ROLE_BASE_LPA, companies, make_features, predict,
    simulate_dataset,
)

# ---------------------------------------------------------------------------
# 1. Train the ML models once at start-up
# ---------------------------------------------------------------------------
print("Training ML models...")
_df = simulate_dataset()
_X = make_features(_df)
ROLE_MODEL = RandomForestClassifier(n_estimators=200, random_state=42).fit(
    _X.drop(columns=["experience_years", "tier"]), _df.job_role)
_Xp = _X.copy()
_Xp["role_code"] = _df.job_role.map({r: i for i, r in enumerate(ROLE_BASE_LPA)})
PKG_MODEL = GradientBoostingRegressor(random_state=42).fit(_Xp, _df.package_lpa)
print("Models ready.\n")


# ---------------------------------------------------------------------------
# 2. TOOLS: plain Python functions the agent is allowed to call
# ---------------------------------------------------------------------------
def _profile(degree, cgpa, internship_months=0, certifications=None):
    certs = set(certifications or [])
    unknown = certs - set(CERTS)
    if unknown:
        raise ValueError(f"Unknown certifications {sorted(unknown)}. Valid: {CERTS}")
    p = {"degree": degree, "cgpa": float(cgpa), "internship_months": int(internship_months)}
    p.update({c: int(c in certs) for c in CERTS})
    return p


def predict_role_and_package(degree, cgpa, internship_months=0, certifications=None, company_tier=2):
    s = _profile(degree, cgpa, internship_months, certifications)
    role, pkg = predict(s, ROLE_MODEL, PKG_MODEL, 0, int(company_tier))
    return {"predicted_role": role, "fresher_package_lpa": round(float(pkg), 2),
            "company_tier": company_tier}


def career_path(degree, cgpa, internship_months=0, certifications=None, company_tier=2):
    s = _profile(degree, cgpa, internship_months, certifications)
    role, _ = predict(s, ROLE_MODEL, PKG_MODEL, 0, int(company_tier))
    path = []
    for yrs, title in zip([0, 3, 5], CAREER_LADDER[role]):
        _, p = predict(s, ROLE_MODEL, PKG_MODEL, yrs, int(company_tier))
        path.append({"year": yrs, "title": title, "package_lpa": round(float(p), 2)})
    return {"starting_role": role, "path": path}


def recommend_certifications(degree, cgpa, internship_months=0, certifications=None, company_tier=2):
    s = _profile(degree, cgpa, internship_months, certifications)
    _, base = predict(s, ROLE_MODEL, PKG_MODEL, 0, int(company_tier))
    out = []
    for c in CERTS:
        if not s[c]:
            role, p = predict(dict(s, **{c: 1}), ROLE_MODEL, PKG_MODEL, 0, int(company_tier))
            out.append({"certification": c, "package_gain_lpa": round(float(p - base), 2),
                        "role_after": role})
    return sorted(out, key=lambda d: -d["package_gain_lpa"])[:3]


def list_companies(tier=None, domain=None):
    c = companies
    if tier:
        c = c[c.tier == int(tier)]
    if domain:
        c = c[c.domain.str.lower() == domain.lower()]
    return c.head(15).to_dict(orient="records")


TOOLS = {
    "predict_role_and_package": predict_role_and_package,
    "career_path": career_path,
    "recommend_certifications": recommend_certifications,
    "list_companies": list_companies,
}

# ---------------------------------------------------------------------------
# 3. Tool descriptions the LLM reads to decide what to call (JSON schema)
# ---------------------------------------------------------------------------
_profile_schema = {
    "type": "object",
    "properties": {
        "degree": {"type": "string", "enum": ["B.Com", "BCA"]},
        "cgpa": {"type": "number", "description": "CGPA out of 10"},
        "internship_months": {"type": "integer"},
        "certifications": {"type": "array", "items": {"type": "string", "enum": CERTS}},
        "company_tier": {"type": "integer", "enum": [1, 2, 3],
                         "description": "1 = large FinTech, 3 = small startup"},
    },
    "required": ["degree", "cgpa"],
}


def _tool(name, desc, params):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


TOOL_SCHEMAS = [
    _tool("predict_role_and_package",
          "Predict the most likely FinTech job role and fresher salary (LPA) in Mumbai.", _profile_schema),
    _tool("career_path",
          "Project job title and salary at 0, 3 and 5 years after graduation.", _profile_schema),
    _tool("recommend_certifications",
          "Rank the certifications the student does not have by how much they raise the package.",
          _profile_schema),
    _tool("list_companies", "List Mumbai FinTech companies, optionally filtered.", {
        "type": "object",
        "properties": {
            "tier": {"type": "integer", "enum": [1, 2, 3]},
            "domain": {"type": "string",
                       "enum": ["Payments", "Lending", "WealthTech", "InsurTech", "RegTech", "Banking-Tech"]},
        },
    }),
]

SYSTEM_PROMPT = f"""You are a FinTech career advisor agent for B.Com and BCA students in Mumbai.
Goal: give each student a clear, personalised career plan.
Steps:
1. If you don't know the student's degree and CGPA, ask for them (also ask about
   certifications and internships). Valid certifications: {CERTS}.
2. Use your tools to get role, package, career path and certification advice.
   Never invent numbers; only use numbers returned by tools.
3. Finish with a short action plan: what to learn next, which companies to target.
Packages are in LPA (lakhs per annum). Note that predictions come from a model trained
on simulated data, so they are estimates."""


# ---------------------------------------------------------------------------
# 4. The AGENT LOOP: think -> call tools -> observe -> repeat -> answer
# ---------------------------------------------------------------------------
def load_settings():
    """Read LLM settings from env vars, else .streamlit/secrets.toml.
    With an API key -> Groq (free cloud). Without one -> local Ollama."""
    import tomllib
    secrets = {}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "secrets.toml")
    if os.path.exists(path):
        with open(path, "rb") as f:
            secrets = tomllib.load(f)
    get = lambda k: os.getenv(k) or secrets.get(k)
    if get("LLM_API_KEY"):
        return (get("LLM_BASE_URL") or "https://api.groq.com/openai/v1",
                get("LLM_API_KEY"),
                get("LLM_MODEL") or "openai/gpt-oss-120b")
    return (get("LLM_BASE_URL") or "http://localhost:11434/v1", "ollama",
            get("LLM_MODEL") or "qwen2.5:7b")


class CareerAgent:
    def __init__(self, client=None, model=None, max_steps=8):
        base_url, api_key, default_model = load_settings()
        self.client = client or OpenAI(base_url=base_url, api_key=api_key)
        self.model = model or default_model
        self.base_url = base_url
        self.max_steps = max_steps
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]  # memory

    def run_tool(self, name, args):
        try:
            result = TOOLS[name](**args)
        except Exception as e:  # errors go back to the LLM so it can fix its call
            result = {"error": str(e)}
        print(f"   [tool] {name}({args})")
        return json.dumps(result)

    def chat(self, user_text):
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(self.max_steps):
            reply = self.client.chat.completions.create(
                model=self.model, messages=self.messages, tools=TOOL_SCHEMAS,
            ).choices[0].message

            if not reply.tool_calls:  # LLM decided it has enough info
                self.messages.append({"role": "assistant", "content": reply.content})
                return reply.content

            self.messages.append({
                "role": "assistant", "content": reply.content or "",
                "tool_calls": [tc.model_dump() for tc in reply.tool_calls]})
            for tc in reply.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                self.messages.append({"role": "tool", "tool_call_id": tc.id,
                                      "content": self.run_tool(tc.function.name, args)})
        return "Sorry, I couldn't finish that within the step limit."


if __name__ == "__main__":
    from openai import APIConnectionError, AuthenticationError, NotFoundError
    agent = CareerAgent()
    print(f"FinTech Career Agent (model: {agent.model}) - type 'exit' to quit\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        try:
            print(f"\nAgent: {agent.chat(q)}\n")
        except APIConnectionError:
            agent.messages.pop()
            print(f"\n[!] Can't reach the LLM at {agent.base_url}.\n"
                  "    Using Groq? Put LLM_API_KEY in .streamlit/secrets.toml\n"
                  "    Using Ollama? Start it with: ollama serve\n")
        except NotFoundError:
            agent.messages.pop()
            print(f"\n[!] Model '{agent.model}' isn't available on your account.\n"
                  "    Pick one from console.groq.com/docs/models and add to secrets.toml:\n"
                  '    LLM_MODEL = "model-name"\n')
        except AuthenticationError:
            agent.messages.pop()
            print("\n[!] Invalid API key. Check LLM_API_KEY in .streamlit/secrets.toml\n")
