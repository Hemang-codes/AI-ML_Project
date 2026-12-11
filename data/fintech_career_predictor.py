"""
FinTech Career Predictor: the data + machine learning part of the project.
For B.Com / BCA students planning FinTech careers in Mumbai.

Project points covered:
  1. Package (salary, LPA) prediction        -> Gradient Boosting regressor
  2. Job role prediction for B.Com / BCA     -> Random Forest classifier
  3. 50 FinTech companies in Mumbai          -> data/mumbai_fintech_companies_real.csv
  4. Certifications for UG students          -> data/certifications.csv + recommender
  5. Career path after 3 / 5 years           -> growth projection

How the data works:
  * REAL data (data/ folder): 50 Mumbai FinTech companies, fresher salary
    benchmarks for each role (Payscale / AmbitionBox), certification facts.
  * SIMULATED training data: there is no public dataset of individual
    students (CGPA, certificates -> job, salary), so student profiles are
    simulated. The salaries in that simulation are CALIBRATED to the real
    Mumbai medians in data/fresher_salaries_mumbai.csv, so predictions land
    in realistic ranges. Replace the simulation with real survey data when
    you have it (same column names).

Run:
  uv run fintech_career_predictor.py            # train, evaluate, save model + chart
  uv run fintech_career_predictor.py --retrain  # same, ignoring any saved model
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# 0. Paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR
MODEL_FILE = BASE_DIR / "models" / "career_models.joblib"
COMPANIES_CSV = DATA_DIR / "mumbai_fintech_companies_real.csv"
SALARIES_CSV = DATA_DIR / "fresher_salaries_mumbai.csv"
CERTS_CSV = DATA_DIR / "certifications.csv"

CERTS = ["NISM", "CFA_L1", "Excel_PowerBI", "SQL", "Python", "ML_AI", "AWS_Cloud"]

ROLES = [
    "Operations / KYC Associate",
    "Risk & Compliance Analyst",
    "Financial Analyst",
    "Data Analyst",
    "Software Developer",
    "AI/ML Analyst",
]

CAREER_LADDER = {  # job titles at year 0, 3 and 5
    "Operations / KYC Associate": ["Operations Associate", "Senior Ops Executive", "Operations Manager"],
    "Risk & Compliance Analyst": ["Compliance Analyst", "Senior Risk Analyst", "Risk Manager"],
    "Financial Analyst": ["Financial Analyst", "Senior Financial Analyst", "Finance / Investment Manager"],
    "Data Analyst": ["Data Analyst", "Senior Data Analyst", "Analytics Lead"],
    "Software Developer": ["Software Developer", "Senior Developer", "Tech Lead"],
    "AI/ML Analyst": ["AI/ML Analyst", "ML Engineer", "Senior ML Engineer / AI Lead"],
}

# Used only if a role has no benchmark in the salary CSV
FALLBACK_ENTRY_LPA = dict(zip(ROLES, [3.5, 4.0, 4.2, 3.6, 3.8, 5.2]))
FALLBACK_GROWTH = 0.10        # 10% per year
EARLY_CAREER_YEARS = 2.5      # Payscale "early-career" = 1-4 years, midpoint 2.5
TIER_MULTIPLIER = {1: 1.20, 2: 1.00, 3: 0.85}   # 1 = large company, 3 = small startup


# ---------------------------------------------------------------------------
# 1. Load the real data
# ---------------------------------------------------------------------------
def _read_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path.name}. Put it in the 'data' folder next to this script: {DATA_DIR}")
    return pd.read_csv(path)


def load_companies():
    df = _read_csv(COMPANIES_CSV)
    for col in ["tier", "employees", "founded"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df["note"] = df["note"].fillna("")
    return df


def load_certifications():
    return _read_csv(CERTS_CSV).fillna("")


def load_salary_benchmarks():
    return _read_csv(SALARIES_CSV)


def calibrate(bench):
    """Starting salary and yearly growth per role, taken from the real benchmarks.
    Entry = first 'Entry-level' median for the role (else 'Early-career').
    Growth = (early-career / entry) ** (1 / 2.5 years), kept between 6% and 20%."""
    entry, growth = {}, {}
    for role in ROLES:
        rows = bench[bench.project_role == role]
        e = rows[rows.experience_level == "Entry-level"].median_lpa.dropna()
        ec = rows[rows.experience_level == "Early-career"].median_lpa.dropna()
        entry[role] = float(e.iloc[0]) if len(e) else float(ec.iloc[0]) if len(ec) else FALLBACK_ENTRY_LPA[role]
        if len(e) and len(ec):
            g = (ec.iloc[0] / e.iloc[0]) ** (1 / EARLY_CAREER_YEARS) - 1
            growth[role] = round(float(np.clip(g, 0.06, 0.20)), 4)
        else:
            growth[role] = FALLBACK_GROWTH
    return entry, growth


COMPANIES = load_companies()
CERT_INFO = load_certifications()
BENCHMARKS = load_salary_benchmarks()
ROLE_ENTRY_LPA, ROLE_GROWTH = calibrate(BENCHMARKS)

_known_tiers = COMPANIES.tier.dropna().value_counts(normalize=True)
TIER_PROBS = [float(_known_tiers.get(t, 0)) for t in (1, 2, 3)] if len(_known_tiers) else [0.27, 0.46, 0.27]


# ---------------------------------------------------------------------------
# 2. Simulated student profiles (calibrated to the real salaries)
# ---------------------------------------------------------------------------
def assign_role(r):
    """Rule-based labels for the simulation only."""
    if r.degree == "BCA" and r.Python and r.ML_AI:
        return "AI/ML Analyst"
    if r.degree == "BCA" and (r.Python or r.AWS_Cloud):
        return "Software Developer"
    if r.SQL and r.Excel_PowerBI:
        return "Data Analyst"
    if r.degree == "B.Com" and r.CFA_L1:
        return "Financial Analyst"
    if r.degree == "B.Com" and r.NISM:
        return "Risk & Compliance Analyst"
    return "Operations / KYC Associate"


def simulate_dataset(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "degree": rng.choice(["B.Com", "BCA"], n),
        "cgpa": rng.uniform(5.5, 9.8, n).round(2),
        "internship_months": rng.choice([0, 2, 3, 6, 12], n, p=[.3, .25, .2, .15, .1]),
        "experience_years": rng.integers(0, 6, n),
        "tier": rng.choice([1, 2, 3], n, p=TIER_PROBS),
    })
    for c in CERTS:  # B.Com students lean towards finance certs, BCA towards tech certs
        tech = c in ["Python", "ML_AI", "AWS_Cloud", "SQL"]
        p = np.where(df.degree == ("BCA" if tech else "B.Com"), 0.45, 0.15)
        df[c] = (rng.random(n) < p).astype(int)

    df["job_role"] = df.apply(assign_role, axis=1)
    flip = rng.random(n) < 0.12          # real hiring is not perfectly rule-based
    df.loc[flip, "job_role"] = rng.choice(ROLES, flip.sum())

    # Profile factor: company size, CGPA, certificates, internships.
    # Divided by its average so the average fresher in each role earns the REAL median.
    factor = (df.tier.map(TIER_MULTIPLIER)
              * (1 + 0.04 * (df.cgpa - 7))
              * (1 + 0.03 * df[CERTS].sum(axis=1))
              * (1 + 0.01 * df.internship_months))
    factor /= factor.mean()

    pkg = (df.job_role.map(ROLE_ENTRY_LPA) * factor
           * (1 + df.job_role.map(ROLE_GROWTH)) ** df.experience_years)
    df["package_lpa"] = (pkg * rng.normal(1, 0.08, n)).round(2)
    return df


def make_features(df):
    X = df[["cgpa", "internship_months", "experience_years", "tier"] + CERTS].copy()
    X["is_BCA"] = (df.degree == "BCA").astype(int)
    X["cert_count"] = df[CERTS].sum(axis=1)
    return X


ROLE_FEATURES_DROP = ["experience_years", "tier"]   # role depends on the student, not the job


# ---------------------------------------------------------------------------
# 3. Train, evaluate, save, load
# ---------------------------------------------------------------------------
def train_models(df):
    X = make_features(df)
    Xr = X.drop(columns=ROLE_FEATURES_DROP)
    Xp = X.assign(role_code=df.job_role.map({r: i for i, r in enumerate(ROLES)}))

    # Evaluate on a held-out 20% split ...
    Xtr, Xte, ytr, yte = train_test_split(Xr, df.job_role, test_size=0.2, random_state=42,
                                          stratify=df.job_role)
    rm = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xtr, ytr)
    role_pred = rm.predict(Xte)
    Ptr, Pte, qtr, qte = train_test_split(Xp, df.package_lpa, test_size=0.2, random_state=42)
    pm = GradientBoostingRegressor(random_state=42).fit(Ptr, qtr)
    pkg_pred = pm.predict(Pte)
    metrics = {
        "role_accuracy": round(accuracy_score(yte, role_pred), 3),
        "role_report": classification_report(yte, role_pred),
        "package_mae_lpa": round(mean_absolute_error(qte, pkg_pred), 3),
        "package_r2": round(r2_score(qte, pkg_pred), 3),
    }

    # ... then refit on all the data for the version the app uses
    role_model = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xr, df.job_role)
    pkg_model = GradientBoostingRegressor(random_state=42).fit(Xp, df.package_lpa)
    return {"role_model": role_model, "pkg_model": pkg_model, "metrics": metrics,
            "calibration": {"entry": ROLE_ENTRY_LPA, "growth": ROLE_GROWTH}}


def load_or_train(retrain=False):
    """Load the saved models; retrain if missing, broken, or the salary data changed."""
    if MODEL_FILE.exists() and not retrain:
        try:
            bundle = joblib.load(MODEL_FILE)
            if bundle.get("calibration") == {"entry": ROLE_ENTRY_LPA, "growth": ROLE_GROWTH}:
                return bundle
        except Exception:
            pass   # e.g. saved with a different scikit-learn version
    bundle = train_models(simulate_dataset())
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_FILE)
    return bundle


# ---------------------------------------------------------------------------
# 4. CareerPredictor: what the agent's tools call
# ---------------------------------------------------------------------------
class CareerPredictor:
    def __init__(self, bundle):
        self.role_model = bundle["role_model"]
        self.pkg_model = bundle["pkg_model"]
        self.metrics = bundle["metrics"]

    @staticmethod
    def make_profile(degree, cgpa, internship_months=0, certifications=None):
        """Validate and clean a student's details."""
        d = str(degree).replace(".", "").replace(" ", "").lower()
        if d not in {"bcom", "bca"}:
            raise ValueError("degree must be 'B.Com' or 'BCA'")
        cgpa = float(cgpa)
        if not 0 <= cgpa <= 10:
            raise ValueError("cgpa must be between 0 and 10")
        certs = set(certifications or [])
        unknown = certs - set(CERTS)
        if unknown:
            raise ValueError(f"Unknown certifications {sorted(unknown)}. Valid: {CERTS}")
        p = {"degree": "B.Com" if d == "bcom" else "BCA", "cgpa": cgpa,
             "internship_months": max(0, int(internship_months or 0))}
        p.update({c: int(c in certs) for c in CERTS})
        return p

    def _features(self, p, years, tier):
        row = {c: p[c] for c in CERTS}
        row.update(cgpa=p["cgpa"], internship_months=p["internship_months"],
                   experience_years=years, tier=tier, is_BCA=int(p["degree"] == "BCA"),
                   cert_count=sum(p[c] for c in CERTS))
        return pd.DataFrame([row])

    def predict(self, p, years=0, tier=2):
        x = self._features(p, years, int(tier))
        role = self.role_model.predict(x[self.role_model.feature_names_in_])[0]
        x["role_code"] = ROLES.index(role)
        return role, float(self.pkg_model.predict(x[self.pkg_model.feature_names_in_])[0])

    def career_path(self, p, tier=2):
        role, _ = self.predict(p, 0, tier)
        path = []
        for years, title in zip([0, 3, 5], CAREER_LADDER[role]):
            _, pkg = self.predict(p, years, tier)
            path.append({"year": years, "title": title, "package_lpa": round(pkg, 2)})
        return {"starting_role": role, "path": path}

    def recommend_certifications(self, p, tier=2, top=3):
        _, base = self.predict(p, 0, tier)
        out = []
        for c in CERTS:
            if not p[c]:
                role, pkg = self.predict(dict(p, **{c: 1}), 0, tier)
                out.append({"certification": c, "package_gain_lpa": round(pkg - base, 2),
                            "role_after": role})
        return sorted(out, key=lambda d: -d["package_gain_lpa"])[:top]


def salary_benchmarks(role=None):
    """Real market salary figures (not model predictions)."""
    b = BENCHMARKS if role is None else BENCHMARKS[BENCHMARKS.project_role == role]
    cols = ["project_role", "source_job_title", "experience_level", "median_lpa",
            "low_lpa", "high_lpa", "range_type", "source"]
    return b[cols].astype(object).where(b[cols].notna(), None).to_dict(orient="records")


# ---------------------------------------------------------------------------
# 5. Run directly: train, evaluate, chart, demo
# ---------------------------------------------------------------------------
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="ignore the saved model")
    args = ap.parse_args()

    df = simulate_dataset()
    df.to_csv(DATA_DIR / "simulated_training_data.csv", index=False)
    bundle = load_or_train(retrain=args.retrain)
    m = bundle["metrics"]

    print("Calibration from real Mumbai salary data")
    for r in ROLES:
        print(f"  {r:<28} entry {ROLE_ENTRY_LPA[r]:.2f} LPA, growth {ROLE_GROWTH[r]:.1%}/yr")
    print(f"\nJOB ROLE MODEL (Random Forest)  accuracy: {m['role_accuracy']}")
    print(m["role_report"])
    print(f"PACKAGE MODEL (Gradient Boosting)  MAE: {m['package_mae_lpa']} LPA   R2: {m['package_r2']}\n")

    # Chart: model's fresher packages vs the real market, and feature importance
    fresh = df[df.experience_years == 0].groupby("job_role").package_lpa.mean().reindex(ROLES)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    y = np.arange(len(ROLES))
    ax[0].barh(y - 0.2, fresh.values, 0.4, label="Simulated training data (avg fresher)", color="#7A8450")
    ax[0].barh(y + 0.2, [ROLE_ENTRY_LPA[r] for r in ROLES], 0.4, label="Real Mumbai median (Payscale)", color="#E0963A")
    ax[0].set_yticks(y, ROLES); ax[0].set_xlabel("LPA"); ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax[0].set_title("Fresher package: model data vs real market")
    names = bundle["pkg_model"].feature_names_in_
    pd.Series(bundle["pkg_model"].feature_importances_, names).sort_values().plot.barh(ax=ax[1], color="#C8503A")
    ax[1].set_title("What drives the package? (feature importance)")
    plt.tight_layout(); plt.savefig(BASE_DIR / "fintech_analysis.png", dpi=120)
    print("Chart saved to fintech_analysis.png\n")

    pred = CareerPredictor(bundle)
    p = pred.make_profile("BCA", 8.2, 3, ["Python"])
    print("DEMO: BCA, CGPA 8.2, Python, 3-month internship (tier 2)")
    for s in pred.career_path(p)["path"]:
        print(f"  Year {s['year']}: {s['title']:<22} {s['package_lpa']:.2f} LPA")
    for r in pred.recommend_certifications(p):
        print(f"  + {r['certification']:<14} +{r['package_gain_lpa']:.2f} LPA  -> {r['role_after']}")


if __name__ == "__main__":
    main()
