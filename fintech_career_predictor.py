"""
FinTech Career & Package Predictor
For B.Com / BCA graduates entering FinTech & AI roles in Mumbai.

Project points covered:
  1. Package (salary, in LPA) prediction           -> Regression model
  2. Job role prediction for B.Com / BCA           -> Classification model
  3. 50 FinTech companies in Mumbai                -> Company table + tiers
  4. Certifications required for UG students       -> Certification recommender
  5. Career path after graduation (3 / 5 years)    -> Growth projection

NOTE: The dataset is SIMULATED, based on general industry patterns, so the
models can be trained and demonstrated. For a stronger project, replace it
with real data collected from job portals (Naukri, LinkedIn, Glassdoor,
AmbitionBox) or a student survey, keeping the same column names.

Run:  pip install pandas numpy scikit-learn matplotlib
      python fintech_career_predictor.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score

np.random.seed(42)

# ---------------------------------------------------------------------------
# POINT 3: 50 FinTech companies in Mumbai (placeholder names; replace with
# real company names from your research). Tier 1 = large/well funded.
# ---------------------------------------------------------------------------
companies = pd.DataFrame({
    "company": [f"FinTech_Co_{i:02d}" for i in range(1, 51)],
    "tier": [1] * 10 + [2] * 20 + [3] * 20,
    "domain": np.random.choice(
        ["Payments", "Lending", "WealthTech", "InsurTech", "RegTech", "Banking-Tech"], 50),
})
TIER_MULTIPLIER = {1: 1.35, 2: 1.10, 3: 0.90}

# ---------------------------------------------------------------------------
# POINT 4: Certifications relevant to FinTech
# ---------------------------------------------------------------------------
CERTS = ["NISM", "CFA_L1", "Excel_PowerBI", "SQL", "Python", "ML_AI", "AWS_Cloud"]

ROLE_BASE_LPA = {
    "Operations / KYC Associate": 3.0,
    "Risk & Compliance Analyst": 4.0,
    "Financial Analyst": 4.5,
    "Data Analyst": 5.0,
    "Software Developer": 5.5,
    "AI/ML Analyst": 6.5,
}

# POINT 5: Typical promotion ladder per role
CAREER_LADDER = {
    "Operations / KYC Associate": ["Operations Associate", "Senior Ops Executive", "Operations Manager"],
    "Risk & Compliance Analyst": ["Compliance Analyst", "Senior Risk Analyst", "Risk Manager"],
    "Financial Analyst": ["Financial Analyst", "Senior Financial Analyst", "Finance / Investment Manager"],
    "Data Analyst": ["Data Analyst", "Senior Data Analyst", "Analytics Lead"],
    "Software Developer": ["Software Developer", "Senior Developer", "Tech Lead"],
    "AI/ML Analyst": ["AI/ML Analyst", "ML Engineer", "Senior ML Engineer / AI Lead"],
}


def assign_role(r):
    """Rule-based labelling used only to simulate realistic data."""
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


def simulate_dataset(n=2500):
    df = pd.DataFrame({
        "degree": np.random.choice(["B.Com", "BCA"], n),
        "cgpa": np.round(np.random.uniform(5.5, 9.8, n), 2),
        "internship_months": np.random.choice([0, 2, 3, 6, 12], n, p=[.3, .25, .2, .15, .1]),
        "experience_years": np.random.randint(0, 6, n),
        "company": np.random.choice(companies.company, n),
    })
    for c in CERTS:  # B.Com students lean finance certs, BCA students lean tech certs
        tech = c in ["Python", "ML_AI", "AWS_Cloud", "SQL"]
        p = np.where(df.degree == ("BCA" if tech else "B.Com"), 0.45, 0.15)
        df[c] = (np.random.rand(n) < p).astype(int)

    df = df.merge(companies[["company", "tier"]], on="company")
    df["job_role"] = df.apply(assign_role, axis=1)
    # Real hiring is not perfectly rule-based: ~12% of people land other roles
    flip = np.random.rand(n) < 0.12
    df.loc[flip, "job_role"] = np.random.choice(list(ROLE_BASE_LPA), flip.sum())

    base = df.job_role.map(ROLE_BASE_LPA)
    pkg = (base
           + (df.cgpa - 7) * 0.35
           + df[CERTS].sum(axis=1) * 0.30
           + df.internship_months * 0.05) * df.tier.map(TIER_MULTIPLIER)
    pkg *= (1.12 ** df.experience_years)          # ~12% yearly growth
    df["package_lpa"] = np.round(pkg * np.random.normal(1, 0.08, n), 2)
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def make_features(df):
    X = df[["cgpa", "internship_months", "experience_years", "tier"] + CERTS].copy()
    X["is_BCA"] = (df.degree == "BCA").astype(int)
    X["cert_count"] = df[CERTS].sum(axis=1)
    return X


def main():
    df = simulate_dataset()
    df.to_csv("fintech_mumbai_dataset.csv", index=False)
    companies.to_csv("mumbai_fintech_companies.csv", index=False)
    print(f"Dataset: {df.shape[0]} records saved to fintech_mumbai_dataset.csv\n")

    X = make_features(df)

    # ---------------- POINT 2: Job role classifier (freshers' features) ----
    Xr = X.drop(columns=["experience_years", "tier"])
    Xtr, Xte, ytr, yte = train_test_split(Xr, df.job_role, test_size=0.2,
                                          random_state=42, stratify=df.job_role)
    role_model = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xtr, ytr)
    print("=== JOB ROLE MODEL (Random Forest) ===")
    print("Accuracy:", round(accuracy_score(yte, role_model.predict(Xte)), 3))
    print(classification_report(yte, role_model.predict(Xte)))

    # ---------------- POINT 1: Package regressor --------------------------
    Xp = X.copy()
    Xp["role_code"] = df.job_role.map({r: i for i, r in enumerate(ROLE_BASE_LPA)})
    Xtr, Xte, ytr, yte = train_test_split(Xp, df.package_lpa, test_size=0.2, random_state=42)
    pkg_model = GradientBoostingRegressor(random_state=42).fit(Xtr, ytr)
    pred = pkg_model.predict(Xte)
    print("=== PACKAGE MODEL (Gradient Boosting) ===")
    print("MAE :", round(mean_absolute_error(yte, pred), 2), "LPA")
    print("R2  :", round(r2_score(yte, pred), 3), "\n")

    # ---------------- Charts ---------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    df[df.experience_years == 0].groupby("job_role").package_lpa.mean().sort_values().plot.barh(ax=ax[0], color="teal")
    ax[0].set_title("Average fresher package by role (LPA)")
    pd.Series(pkg_model.feature_importances_, Xp.columns).sort_values().plot.barh(ax=ax[1], color="orange")
    ax[1].set_title("What drives the package? (feature importance)")
    plt.tight_layout(); plt.savefig("fintech_analysis.png", dpi=120)
    print("Charts saved to fintech_analysis.png\n")

    # ---------------- Demo for one student --------------------------------
    student = {"degree": "B.Com", "cgpa": 7.8, "internship_months": 3,
               "NISM": 1, "CFA_L1": 0, "Excel_PowerBI": 1, "SQL": 0,
               "Python": 0, "ML_AI": 0, "AWS_Cloud": 0}
    career_report(student, role_model, pkg_model, target_tier=2)


def student_row(s, exp, tier):
    row = {c: s[c] for c in CERTS}
    row.update(cgpa=s["cgpa"], internship_months=s["internship_months"],
               experience_years=exp, tier=tier,
               is_BCA=int(s["degree"] == "BCA"), cert_count=sum(s[c] for c in CERTS))
    return pd.DataFrame([row])


def predict(s, role_model, pkg_model, exp=0, tier=2):
    x = student_row(s, exp, tier)
    role = role_model.predict(x.drop(columns=["experience_years", "tier"])[role_model.feature_names_in_])[0]
    x["role_code"] = list(ROLE_BASE_LPA).index(role)
    return role, pkg_model.predict(x[pkg_model.feature_names_in_])[0]


def career_report(s, role_model, pkg_model, target_tier=2):
    role, pkg0 = predict(s, role_model, pkg_model, 0, target_tier)
    print("=" * 60)
    print(f"STUDENT: {s['degree']}, CGPA {s['cgpa']}, certs: "
          f"{[c for c in CERTS if s[c]] or 'none'}")
    print(f"Predicted role      : {role}")
    print(f"Fresher package     : {pkg0:.2f} LPA (Tier-{target_tier} Mumbai FinTech)")

    # POINT 5: career path
    print("\nCAREER PATH")
    ladder = CAREER_LADDER[role]
    for yrs, title in zip([0, 3, 5], ladder):
        _, p = predict(s, role_model, pkg_model, yrs, target_tier)
        print(f"  Year {yrs}: {title:<32} ~{p:.2f} LPA")

    # POINT 4: which certification adds the most value?
    print("\nRECOMMENDED CERTIFICATIONS (gain in fresher package)")
    gains = []
    for c in CERTS:
        if not s[c]:
            new = dict(s, **{c: 1})
            new_role, p = predict(new, role_model, pkg_model, 0, target_tier)
            gains.append((c, p - pkg0, new_role))
    for c, g, r in sorted(gains, key=lambda t: -t[1])[:3]:
        print(f"  + {c:<14} -> +{g:.2f} LPA  (role: {r})")
    print("=" * 60)


if __name__ == "__main__":
    main()
