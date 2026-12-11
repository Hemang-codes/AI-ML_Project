"""
FinTech Career Agent: the agentic AI part of the project.

The LLM is the "brain": it talks to the student, decides which tool to call
and when, reads the results and keeps going until it can answer.
The tools are plain Python functions built on fintech_career_predictor.py:

  ML model tools                    Real data tools
  - predict_role_and_package        - list_companies         (50 Mumbai FinTechs)
  - career_path                     - get_certification_info (official facts)
  - recommend_certifications        - get_market_salaries    (Payscale / AmbitionBox)

LLM settings come from environment variables or .streamlit/secrets.toml:
  LLM_API_KEY (Groq key)  -> Groq cloud (default model openai/gpt-oss-120b)
  no key                  -> local Ollama (default model qwen2.5:7b)

Run in the terminal:  uv run agent.py
"""

import json
import os
import re

from openai import OpenAI

import sys
from pathlib import Path

# Add the data directory to Python's module search path
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

import fintech_career_predictor as fcp

# ---------------------------------------------------------------------------
# 1. Load the ML models (trained once, then loaded from models/)
# ---------------------------------------------------------------------------
print("Loading ML models...")
PREDICTOR = fcp.CareerPredictor(fcp.load_or_train())
print("Models ready.\n")

DOMAINS = ["Lending", "Payments", "WealthTech", "InsurTech", "RegTech",
           "Banking-Tech", "Crypto", "Neobanking"]


# ---------------------------------------------------------------------------
# 2. TOOLS: plain Python functions the agent is allowed to call
# ---------------------------------------------------------------------------
def predict_role_and_package(degree, cgpa, internship_months=0, certifications=None, company_tier=2):
    p = PREDICTOR.make_profile(degree, cgpa, internship_months, certifications)
    role, pkg = PREDICTOR.predict(p, 0, company_tier)
    return {"predicted_role": role, "fresher_package_lpa": round(pkg, 2),
            "company_tier": company_tier, "type": "ML model estimate"}


def career_path(degree, cgpa, internship_months=0, certifications=None, company_tier=2):
    p = PREDICTOR.make_profile(degree, cgpa, internship_months, certifications)
    return PREDICTOR.career_path(p, company_tier)

def recommend_certifications(degree, cgpa, internship_months=0, certifications=None, company_tier=2):
    p = PREDICTOR.make_profile(degree, cgpa, internship_months, certifications)
    recs = PREDICTOR.recommend_certifications(p, company_tier)
    min_gain = PREDICTOR.metrics["package_mae_lpa"]
    return [r for r in recs if r["package_gain_lpa"] >= min_gain]

def list_companies(domain=None, tier=None, limit=10):
    c = fcp.COMPANIES[~fcp.COMPANIES.note.str.contains("consider removing", case=False)]
    if tier:
        c = c[c.tier == int(tier)]
    if domain:
        c = c[c.domain.str.contains(domain, case=False, na=False)]
    cols = ["company", "domain", "tier", "employees", "founded"]
    rows = c[cols].head(int(limit))
    return {"total_matching": len(c),
            "companies": rows.astype(object).where(rows.notna(), None).to_dict(orient="records")}


def get_certification_info(cert_key):
    rows = fcp.CERT_INFO[fcp.CERT_INFO.cert_key == cert_key]
    if rows.empty:
        raise ValueError(f"Unknown certification. Valid: {fcp.CERTS}")
    return rows.drop(columns=["official_url"]).to_dict(orient="records")


def get_market_salaries(role=None):
    return {"type": "Real market data (not a model prediction)",
            "benchmarks": fcp.salary_benchmarks(role)}


TOOLS = {f.__name__: f for f in [predict_role_and_package, career_path, recommend_certifications,
                                 list_companies, get_certification_info, get_market_salaries]}

# ---------------------------------------------------------------------------
# 3. Tool descriptions: the LLM reads these to decide what to call
# ---------------------------------------------------------------------------
_profile_schema = {
    "type": "object",
    "properties": {
        "degree": {"type": "string", "enum": ["B.Com", "BCA"]},
        "cgpa": {"type": "number", "description": "CGPA out of 10"},
        "internship_months": {"type": "integer"},
        "certifications": {"type": "array", "items": {"type": "string", "enum": fcp.CERTS}},
        "company_tier": {"type": "integer", "enum": [1, 2, 3],
                         "description": "1 = large company (1500+ staff), 2 = mid-size, 3 = small. Default 2."},
    },
    "required": ["degree", "cgpa"],
}


def _tool(name, desc, params):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


TOOL_SCHEMAS = [
    _tool("predict_role_and_package",
          "ML model: most likely entry role and fresher salary (LPA) in Mumbai FinTech.", _profile_schema),
    _tool("career_path",
          "ML model: job title and salary at year 0, 3 and 5. Use whenever the student asks "
          "about growth or a career plan.", _profile_schema),
    _tool("recommend_certifications",
          "ML model: ranks the certifications the student does not have by package gain.",
          _profile_schema),
    _tool("list_companies", "Real list of Mumbai FinTech companies, optionally filtered.", {
        "type": "object",
        "properties": {
            "domain": {"type": "string", "enum": DOMAINS},
            "tier": {"type": "integer", "enum": [1, 2, 3]},
            "limit": {"type": "integer", "description": "How many to return (default 10)"},
        },
    }),
    _tool("get_certification_info",
          "Verified facts about a certification: full exam name, provider, fee, format, validity, "
          "eligibility. Use before stating any exam name, fee or rule.", {
              "type": "object",
              "properties": {"cert_key": {"type": "string", "enum": fcp.CERTS}},
              "required": ["cert_key"],
          }),
    _tool("get_market_salaries",
          "Real Mumbai salary benchmarks from Payscale / AmbitionBox for a role (or all roles). "
          "Use to compare the model's estimate with the real market.", {
              "type": "object",
              "properties": {"role": {"type": "string", "enum": fcp.ROLES}},
          }),
]

SYSTEM_PROMPT = f"""You are a FinTech career advisor agent for B.Com and BCA students in Mumbai.
Goal: give each student a clear, personalised career plan.

Steps:
1. If you don't know the student's degree and CGPA, ask for them (also ask about
   certifications and internships). Valid certification names: {fcp.CERTS}.
2. Use the ML tools for role, package, career path and certification advice.
3. Use list_companies for companies, get_certification_info for exam facts, and
   get_market_salaries when it helps to compare with the real market.
4. Finish with a short action plan. Keep the whole answer under about 300 words.

Rules against making things up:
- Every salary, gain or path figure must come from a tool result in this conversation.
- For companies, state only what list_companies returns (name, domain, tier,
  employees, founded). Never claim anything about their hiring, programmes or culture.
- Only state exam names, fees or rules returned by get_certification_info. If a field
  says "Check official site", say the student should check the official site.
- If you are unsure of a fact, say so. If a question is not about FinTech careers,
  politely say what you can help with.
- Use exam names exactly as get_certification_info returns them.
- Never say or imply that following the plan guarantees a role or salary.
- Describe listed companies as ones to research, not as ones that are hiring.

Style: packages are in LPA (lakhs per annum). Write "about" or "≈" for approximate
values, never the tilde character. Mention once that predictions are model estimates
calibrated to Mumbai market data."""


# ---------------------------------------------------------------------------
# 4. LLM settings
# ---------------------------------------------------------------------------
def load_settings():
    """Env vars first, then .streamlit/secrets.toml. Key -> Groq, no key -> Ollama."""
    import tomllib
    secrets = {}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "secrets.toml")
    if os.path.exists(path):
        with open(path, "rb") as f:
            secrets = tomllib.load(f)
    get = lambda k: os.getenv(k) or secrets.get(k)
    if get("LLM_API_KEY"):
        return (get("LLM_BASE_URL") or "https://api.groq.com/openai/v1",
                get("LLM_API_KEY"), get("LLM_MODEL") or "openai/gpt-oss-120b")
    return (get("LLM_BASE_URL") or "http://localhost:11434/v1", "ollama",
            get("LLM_MODEL") or "qwen2.5:7b")


def clean_answer(text):
    """Markdown turns '~~' into strike-through, so replace tildes before numbers."""
    return re.sub(r"~+(?=\s?[₹\d])", "≈", text or "")


# ---------------------------------------------------------------------------
# 5. The AGENT LOOP: think -> call tools -> observe -> repeat -> answer
# ---------------------------------------------------------------------------
class CareerAgent:
    def __init__(self, client=None, model=None, max_steps=8):
        base_url, api_key, default_model = load_settings()
        self.client = client or OpenAI(base_url=base_url, api_key=api_key)
        self.model = model or default_model
        self.base_url = base_url
        self.max_steps = max_steps
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]   # memory

    def run_tool(self, name, args):
        try:
            result = TOOLS[name](**args)
        except Exception as e:   # errors go back to the LLM so it can fix its call
            result = {"error": str(e)}
        print(f"   [tool] {name}({args})")
        return json.dumps(result, default=str, ensure_ascii=False)

    def chat(self, user_text):
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(self.max_steps):
            reply = self.client.chat.completions.create(
                model=self.model, messages=self.messages, tools=TOOL_SCHEMAS,
                temperature=0.2,   # low = consistent, factual answers
            ).choices[0].message

            if not reply.tool_calls:   # the LLM decided it has enough information
                answer = clean_answer(reply.content)
                self.messages.append({"role": "assistant", "content": answer})
                return answer

            self.messages.append({
                "role": "assistant", "content": reply.content or "",
                "tool_calls": [tc.model_dump() for tc in reply.tool_calls]})
            for tc in reply.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                self.messages.append({"role": "tool", "tool_call_id": tc.id,
                                      "content": self.run_tool(tc.function.name, args)})
        return "Sorry, I couldn't finish that within the step limit. Please try a simpler question."


# ---------------------------------------------------------------------------
# 6. Terminal chat
# ---------------------------------------------------------------------------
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
