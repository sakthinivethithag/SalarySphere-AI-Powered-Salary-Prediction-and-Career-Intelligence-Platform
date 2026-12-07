"""
SalarySphere v2 – Enhanced ML Training Pipeline
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib, json, os

np.random.seed(42)

from data.master_data import (
    ALL_ROLES, ROLE_DOMAIN_MAP, ROLE_SKILLS,
    COUNTRY_SALARY_MULTIPLIER, get_role_skills
)

# ── Base salary by domain (USD) ──────────────────────────────────────────────
DOMAIN_SALARY = {
    "Software Engineering":    (75000, 175000),
    "Data Science & AI":       (85000, 200000),
    "Data Engineering":        (80000, 170000),
    "Cloud & DevOps":          (80000, 165000),
    "Cybersecurity":           (78000, 160000),
    "Product & Management":    (85000, 190000),
    "Design & UX":             (65000, 145000),
    "Finance & Accounting":    (70000, 180000),
    "Marketing & Growth":      (55000, 135000),
    "Sales & Business Development": (55000, 160000),
    "Healthcare & Life Sciences":   (65000, 145000),
    "Human Resources":         (55000, 130000),
    "Legal & Compliance":      (70000, 160000),
    "IoT & Hardware":          (75000, 155000),
    "Education & Research":    (55000, 120000),
}

EDUCATIONS = {"PhD": 1.22, "Master's": 1.10, "Bachelor's": 1.0, "Associate's": 0.88, "Bootcamp/Self-Taught": 0.82}
INDUSTRIES = [
    "Technology","Software & SaaS","Artificial Intelligence","Cybersecurity","Cloud Computing",
    "Finance & Banking","Investment & Capital Markets","Insurance","Fintech",
    "Healthcare & Hospitals","Pharmaceuticals","Biotechnology","MedTech",
    "E-Commerce & Retail","FMCG & Consumer Goods","Automotive","Aerospace & Defense",
    "Manufacturing & Industrial","Energy & Utilities","Oil & Gas","Renewable Energy",
    "Consulting & Professional Services","Legal Services","Accounting & Audit",
    "Media & Entertainment","Advertising & Marketing","Gaming","EdTech & Education",
    "Logistics & Supply Chain","Real Estate & PropTech","Telecommunications",
    "Government & Public Sector","Non-Profit & NGO","Startup & Venture",
    "Research & Academia","Travel & Hospitality","Food & Beverage",
    "HR & Talent Technology","Sports & Fitness","Fashion & Apparel",
]
COMPANY_SIZES = {"Startup (<50)": 0.85, "Small (50-200)": 0.92, "Mid (200-1000)": 1.0, "Large (1000-5000)": 1.08, "Enterprise (5000+)": 1.15}

def generate_dataset(n=8000):
    countries = list(COUNTRY_SALARY_MULTIPLIER.keys())
    records = []
    for _ in range(n):
        role = np.random.choice(ALL_ROLES)
        domain = ROLE_DOMAIN_MAP.get(role, "Software Engineering")
        country = np.random.choice(countries)
        education = np.random.choice(list(EDUCATIONS.keys()), p=[0.07,0.26,0.46,0.11,0.10])
        experience = min(max(round(np.random.exponential(5.5) + 0.5, 1), 0.5), 32)
        industry = np.random.choice(INDUSTRIES)
        company_size = np.random.choice(list(COMPANY_SIZES.keys()))
        num_certs = np.random.randint(0, 5)
        resume_score = np.random.randint(30, 100)

        role_skills = get_role_skills(role)
        n_skills = np.random.randint(2, len(role_skills)+1)
        person_skills = np.random.choice(role_skills, min(n_skills, len(role_skills)), replace=False)

        base_min, base_max = DOMAIN_SALARY.get(domain, (60000, 130000))
        base = np.random.uniform(base_min, base_max)

        # Factors
        exp_f  = 1 + (experience ** 0.58) * 0.038
        edu_f  = EDUCATIONS[education]
        loc_f  = COUNTRY_SALARY_MULTIPLIER.get(country, 0.4)
        skill_f = 1 + len(person_skills) * 0.013
        high_pay = ["Finance & Banking","Investment & Capital Markets","Artificial Intelligence",
                     "Cybersecurity","Cloud Computing","Fintech","Software & SaaS"]
        med_pay  = ["Technology","Healthcare & Hospitals","Pharmaceuticals","Biotechnology",
                    "Consulting & Professional Services","E-Commerce & Retail","Aerospace & Defense"]
        ind_f = 1.18 if industry in high_pay else (1.10 if industry in med_pay else 1.0)
        size_f = COMPANY_SIZES[company_size]
        cert_f = 1 + num_certs * 0.025
        resume_f = 1 + (resume_score - 50) * 0.002
        noise  = np.random.normal(1.0, 0.055)

        salary_usd = base * exp_f * edu_f * loc_f * skill_f * ind_f * size_f * cert_f * resume_f * noise
        salary_usd = max(8000, round(salary_usd, -2))

        records.append({
            "role": role, "domain": domain, "country": country,
            "education": education, "experience": experience,
            "industry": industry, "company_size": company_size,
            "num_skills": len(person_skills), "num_certs": num_certs,
            "resume_score": resume_score, "salary_usd": int(salary_usd),
        })
    return pd.DataFrame(records)

def build_features(df):
    le_role    = LabelEncoder(); df["role_enc"]    = le_role.fit_transform(df["role"])
    le_domain  = LabelEncoder(); df["domain_enc"]  = le_domain.fit_transform(df["domain"])
    le_country = LabelEncoder(); df["country_enc"] = le_country.fit_transform(df["country"])
    le_edu     = LabelEncoder(); df["edu_enc"]     = le_edu.fit_transform(df["education"])
    le_ind     = LabelEncoder(); df["ind_enc"]     = le_ind.fit_transform(df["industry"])
    le_size    = LabelEncoder(); df["size_enc"]    = le_size.fit_transform(df["company_size"])
    FEAT = ["role_enc","domain_enc","country_enc","edu_enc","ind_enc","size_enc",
            "experience","num_skills","num_certs","resume_score"]
    return df, FEAT, le_role, le_domain, le_country, le_edu, le_ind, le_size

def train_and_save(out_dir=None):
    if out_dir is None:
        out_dir = os.path.dirname(__file__)
    os.makedirs(out_dir, exist_ok=True)
    print("Generating dataset (8,000 records)...")
    df = generate_dataset(8000)
    df.to_csv(os.path.join(out_dir, "hr_dataset.csv"), index=False)
    print(f"Dataset shape: {df.shape}")

    df, FEAT, le_role, le_domain, le_country, le_edu, le_ind, le_size = build_features(df)
    X = df[FEAT]; y = df["salary_usd"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Gradient Boosting...")
    model = GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.07,
                                       subsample=0.85, min_samples_leaf=8, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2  = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse= np.sqrt(mean_squared_error(y_test, preds))
    print(f"R²={r2:.4f}  MAE=${mae:,.0f}  RMSE=${rmse:,.0f}")

    # Save
    joblib.dump(model,      os.path.join(out_dir, "best_model.pkl"))
    joblib.dump(le_role,    os.path.join(out_dir, "le_role.pkl"))
    joblib.dump(le_domain,  os.path.join(out_dir, "le_domain.pkl"))
    joblib.dump(le_country, os.path.join(out_dir, "le_country.pkl"))
    joblib.dump(le_edu,     os.path.join(out_dir, "le_edu.pkl"))
    joblib.dump(le_ind,     os.path.join(out_dir, "le_ind.pkl"))
    joblib.dump(le_size,    os.path.join(out_dir, "le_size.pkl"))

    meta = {
        "feature_cols": FEAT,
        "roles": list(le_role.classes_),
        "domains": list(le_domain.classes_),
        "countries": list(le_country.classes_),
        "educations": list(le_edu.classes_),
        "industries": list(le_ind.classes_),
        "company_sizes": list(le_size.classes_),
        "model_r2": round(r2, 4),
        "model_mae": round(mae, 2),
        "model_rmse": round(rmse, 2),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("All artifacts saved.")
    return df, meta

if __name__ == "__main__":
    train_and_save()
