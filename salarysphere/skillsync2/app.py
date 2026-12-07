"""
SalarySphere v2 – Complete Flask Backend
"""
from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import joblib, json, os, sqlite3, io, base64, re
from datetime import datetime

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

# ── Load ML Artifacts ────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

model      = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
le_role    = joblib.load(os.path.join(MODEL_DIR, "le_role.pkl"))
le_domain  = joblib.load(os.path.join(MODEL_DIR, "le_domain.pkl"))
le_country = joblib.load(os.path.join(MODEL_DIR, "le_country.pkl"))
le_edu     = joblib.load(os.path.join(MODEL_DIR, "le_edu.pkl"))
le_ind     = joblib.load(os.path.join(MODEL_DIR, "le_ind.pkl"))
le_size    = joblib.load(os.path.join(MODEL_DIR, "le_size.pkl"))
with open(os.path.join(MODEL_DIR, "meta.json")) as f:
    meta = json.load(f)
df_data = pd.read_csv(os.path.join(MODEL_DIR, "hr_dataset.csv"))

from data.master_data import (
    JOB_ROLES, ALL_ROLES, ROLE_DOMAIN_MAP, LOCATION_DATA,
    COUNTRY_CURRENCY, get_role_skills, get_certifications,
    get_salary_multiplier, ROLE_SKILLS
)

# ── SQLite ────────────────────────────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(__file__), "salarysphere.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT,
        role TEXT, country TEXT, education TEXT, industry TEXT, company_size TEXT,
        experience REAL, num_skills INTEGER, num_certs INTEGER,
        resume_score INTEGER, predicted_salary_usd INTEGER, currency_code TEXT
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS chatlog (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT,
        user_msg TEXT, bot_reply TEXT
    )""")
    conn.commit(); conn.close()

init_db()

# ── Helpers ───────────────────────────────────────────────────────────────────
FEAT_COLS = ["role_enc","domain_enc","country_enc","edu_enc","ind_enc","size_enc",
             "experience","num_skills","num_certs","resume_score"]

def safe_encode(le, val):
    if val in le.classes_:
        return int(le.transform([val])[0])
    return 0

def predict_usd(role, country, education, industry, company_size,
                experience, num_skills, num_certs, resume_score):
    domain = ROLE_DOMAIN_MAP.get(role, "Software Engineering")
    feat = pd.DataFrame([[
        safe_encode(le_role,    role),
        safe_encode(le_domain,  domain),
        safe_encode(le_country, country),
        safe_encode(le_edu,     education),
        safe_encode(le_ind,     industry),
        safe_encode(le_size,    company_size),
        float(experience),
        int(num_skills),
        int(num_certs),
        int(resume_score),
    ]], columns=FEAT_COLS)
    return max(5000, int(round(model.predict(feat)[0], -2)))

def convert_currency(usd_amount, country):
    info = COUNTRY_CURRENCY.get(country, {"code":"USD","symbol":"$","name":"US Dollar","usd_rate":1})
    local = usd_amount * info["usd_rate"]
    return {
        "usd": usd_amount,
        "local": round(local, -2 if local > 10000 else -1),
        "symbol": info["symbol"],
        "code": info["code"],
        "name": info["name"],
        "rate": info["usd_rate"],
    }

def format_salary(amount, symbol, code):
    if amount >= 1_000_000:
        return f"{symbol}{amount/1_000_000:.2f}M {code}"
    elif amount >= 1_000:
        return f"{symbol}{amount:,.0f} {code}"
    return f"{symbol}{amount:.0f} {code}"

# ── Pages ─────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")

EXPANDED_INDUSTRIES = [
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

@app.route("/predict")
def predict_page():
    return render_template("predict.html",
        job_roles=JOB_ROLES,
        educations=["Bachelor's","Master's","PhD","Associate's","Bootcamp/Self-Taught"],
        industries=EXPANDED_INDUSTRIES,
        company_sizes=["Startup (<50)","Small (50-200)","Mid (200-1000)","Large (1000-5000)","Enterprise (5000+)"],
    )

@app.route("/analytics")
def analytics_page():
    return render_template("analytics.html")

@app.route("/career")
def career_page():
    return render_template("career.html", job_roles=JOB_ROLES)

@app.route("/chatbot")
def chatbot_page():
    return render_template("chatbot.html")

# ── API: Location Data ────────────────────────────────────────────────────────
@app.route("/api/location/continents")
def api_continents():
    return jsonify(sorted(LOCATION_DATA.keys()))

@app.route("/api/location/countries/<continent>")
def api_countries(continent):
    data = LOCATION_DATA.get(continent, {})
    return jsonify(sorted(data.keys()))

@app.route("/api/location/states/<continent>/<country>")
def api_states(continent, country):
    data = LOCATION_DATA.get(continent, {}).get(country, {})
    return jsonify(sorted(data.keys()))

@app.route("/api/location/cities/<continent>/<country>/<state>")
def api_cities(continent, country, state):
    data = LOCATION_DATA.get(continent, {}).get(country, {}).get(state, [])
    return jsonify(sorted(data))

@app.route("/api/location/currency/<country>")
def api_currency(country):
    info = COUNTRY_CURRENCY.get(country, {"code":"USD","symbol":"$","name":"US Dollar","usd_rate":1})
    return jsonify(info)

# ── API: Role Skills ──────────────────────────────────────────────────────────
@app.route("/api/role/skills/<path:role>")
def api_role_skills(role):
    skills = get_role_skills(role)
    return jsonify({"skills": skills, "domain": ROLE_DOMAIN_MAP.get(role, "")})

# ── API: Salary Prediction ────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        d = request.get_json(force=True)
        role         = d.get("role", "Software Engineer")
        country      = d.get("country", "United States")
        education    = d.get("education", "Bachelor's")
        industry     = d.get("industry", "Tech")
        company_size = d.get("company_size", "Mid (200-1000)")
        experience   = float(d.get("experience", 3))
        skills       = d.get("skills", [])
        num_certs    = int(d.get("num_certs", 0))
        resume_score = int(d.get("resume_score", 60))
        num_skills   = len(skills) if skills else int(d.get("num_skills", 5))

        salary_usd = predict_usd(role, country, education, industry, company_size,
                                  experience, num_skills, num_certs, resume_score)
        curr = convert_currency(salary_usd, country)

        # Range ±10%
        low_usd  = int(salary_usd * 0.90)
        high_usd = int(salary_usd * 1.10)
        low_loc  = int(low_usd  * curr["rate"])
        high_loc = int(high_usd * curr["rate"])

        # Benchmarks (USD) — compare within same country for fairness,
        # since raw USD salaries differ hugely by country cost-of-living.
        domain = ROLE_DOMAIN_MAP.get(role, "Software Engineering")
        country_rows = df_data[df_data["country"] == country]
        market_avg_usd = int(country_rows["salary_usd"].mean()) if len(country_rows) > 0 else int(df_data["salary_usd"].mean())

        role_country_rows = df_data[(df_data["role"] == role) & (df_data["country"] == country)]
        if len(role_country_rows) >= 5:
            role_avg_usd = int(role_country_rows["salary_usd"].mean())
        else:
            role_rows = df_data[df_data["role"] == role]
            role_avg_usd = int(role_rows["salary_usd"].mean()) if len(role_rows) > 0 else salary_usd

        country_avg_usd = market_avg_usd

        vs_market = round((salary_usd - market_avg_usd) / market_avg_usd * 100, 1)
        vs_role   = round((salary_usd - role_avg_usd)   / role_avg_usd   * 100, 1)

        # Feature importance
        fi = model.feature_importances_
        feat_names = ["Job Role","Domain","Country","Education","Industry","Company Size",
                      "Experience","Skills","Certifications","Resume Score"]
        contribs = sorted(
            [{"feature": n, "importance": round(float(v)*100, 1)} for n, v in zip(feat_names, fi)],
            key=lambda x: x["importance"], reverse=True
        )[:6]

        # Tier — percentile within the SAME country (fair local comparison)
        if len(country_rows) >= 10:
            percentile = float(np.mean(country_rows["salary_usd"] <= salary_usd) * 100)
        else:
            percentile = float(np.mean(df_data["salary_usd"] <= salary_usd) * 100)
        tier = "Top 5%" if percentile >= 95 else "Top 10%" if percentile >= 90 else "Top 25%" if percentile >= 75 else "Median" if percentile >= 50 else "Below Median"

        # Alert
        alert = None
        if vs_market < -20:
            alert = {"type":"warning","msg":f"Your salary is below the average for {role} roles in {country}. Consider upskilling, certifications, or negotiating."}
        elif vs_market > 25:
            alert = {"type":"success","msg":f"Excellent! Your profile commands a premium above the average for {role} roles in {country}."}

        # Forecast
        g = 0.065 if country in ["United States","Switzerland","Singapore"] else 0.05
        forecast = []
        for yr in [1,2,3,5,7,10]:
            proj_usd = int(salary_usd * ((1+g)**yr) * (1 + yr*0.008))
            proj_curr = convert_currency(proj_usd, country)
            forecast.append({
                "year": yr,
                "salary_usd": proj_usd,
                "salary_local": proj_curr["local"],
                "formatted": format_salary(proj_curr["local"], curr["symbol"], curr["code"]),
            })

        # Save to DB
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""INSERT INTO predictions
            (created_at,role,country,education,industry,company_size,experience,
             num_skills,num_certs,resume_score,predicted_salary_usd,currency_code)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now().isoformat(), role, country, education, industry, company_size,
             experience, num_skills, num_certs, resume_score, salary_usd, curr["code"]))
        conn.commit(); conn.close()

        return jsonify({
            "success": True,
            "salary_usd": salary_usd,
            "salary_local": curr["local"],
            "salary_formatted": format_salary(curr["local"], curr["symbol"], curr["code"]),
            "range_low_formatted": format_salary(low_loc, curr["symbol"], curr["code"]),
            "range_high_formatted": format_salary(high_loc, curr["symbol"], curr["code"]),
            "currency": curr,
            "market_avg_usd": market_avg_usd,
            "role_avg_usd": role_avg_usd,
            "country_avg_usd": country_avg_usd,
            "market_avg_formatted": format_salary(convert_currency(market_avg_usd, country)["local"], curr["symbol"], curr["code"]),
            "role_avg_formatted":   format_salary(convert_currency(role_avg_usd, country)["local"],   curr["symbol"], curr["code"]),
            "vs_market": vs_market,
            "vs_role": vs_role,
            "tier": tier,
            "percentile": round(percentile, 1),
            "contributions": contribs,
            "alert": alert,
            "forecast": forecast,
            "domain": domain,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# ── API: Skill Gap ─────────────────────────────────────────────────────────────
@app.route("/api/skillgap", methods=["POST"])
def api_skillgap():
    d = request.get_json(force=True)
    target_role    = d.get("target_role","Data Scientist")
    current_skills = set(d.get("current_skills",[]))
    required       = set(get_role_skills(target_role))
    missing  = list(required - current_skills)
    matched  = list(required & current_skills)
    coverage = round(len(matched)/len(required)*100) if required else 100
    salary_boost = len(missing) * 3500
    # Bonus skills from similar roles in same domain
    domain = ROLE_DOMAIN_MAP.get(target_role,"")
    bonus = []
    for r, skills in ROLE_SKILLS.items():
        if ROLE_DOMAIN_MAP.get(r,"") == domain and r != target_role:
            bonus.extend([s for s in skills if s not in required and s not in current_skills])
    bonus = list(dict.fromkeys(bonus))[:6]
    certs = get_certifications(target_role)
    return jsonify({
        "target_role":target_role,"required":list(required),
        "matched":matched,"missing":missing,"coverage":coverage,
        "bonus_skills":bonus,"salary_boost":salary_boost,"certifications":certs,
    })

# ── API: Career Path ───────────────────────────────────────────────────────────
CAREER_PATHS = {
    "Data Scientist":    ["Senior Data Scientist","Lead Data Scientist","Principal Data Scientist","Head of Data Science","VP of AI/ML","Chief Data Officer"],
    "Software Engineer": ["Senior Software Engineer","Staff Engineer","Principal Engineer","Distinguished Engineer","VP Engineering","CTO"],
    "ML Engineer":       ["Senior ML Engineer","Staff ML Engineer","Principal ML Engineer","Head of ML","VP of AI","Chief AI Officer"],
    "Data Engineer":     ["Senior Data Engineer","Lead Data Engineer","Principal Data Engineer","Data Architect","VP Data Engineering"],
    "Data Analyst":      ["Senior Data Analyst","Lead Analyst","Analytics Manager","Director of Analytics","VP Analytics"],
    "Product Manager":   ["Senior PM","Group PM","Director of Product","VP Product","Chief Product Officer"],
    "DevOps Engineer":   ["Senior DevOps","Staff DevOps","Platform Engineer","Principal SRE","VP Infrastructure","CTO"],
    "UX Designer":       ["Senior UX Designer","Lead Designer","Principal Designer","Head of Design","VP Design","CDO"],
    "Financial Analyst": ["Senior Financial Analyst","Finance Manager","Director of Finance","VP Finance","CFO"],
}

@app.route("/api/career_path", methods=["POST"])
def api_career_path():
    d = request.get_json(force=True)
    role       = d.get("role","Data Scientist")
    experience = float(d.get("experience",3))
    country    = d.get("country","United States")
    education  = d.get("education","Bachelor's")
    industry   = d.get("industry","Tech")
    company_size = d.get("company_size","Mid (200-1000)")

    curr_usd = predict_usd(role, country, education, industry, company_size, experience, 6, 1, 65)
    curr_info = COUNTRY_CURRENCY.get(country, {"symbol":"$","code":"USD","usd_rate":1})

    # Find best matching path
    path_key = next((k for k in CAREER_PATHS if k.lower() in role.lower() or role.lower() in k.lower()), None)
    if not path_key:
        domain = ROLE_DOMAIN_MAP.get(role,"")
        steps_titles = [f"Senior {role}",f"Lead {role}",f"Principal {role}","Director","VP","C-Suite"]
    else:
        steps_titles = CAREER_PATHS[path_key]

    steps = []
    for i, title in enumerate(steps_titles[:5]):
        yr = (i+1)*2
        sal_usd = int(curr_usd * (1.18 + i*0.14))
        sal_local = int(sal_usd * curr_info.get("usd_rate",1))
        steps.append({
            "role": title, "years_from_now": yr,
            "salary_usd": sal_usd,
            "salary_formatted": format_salary(sal_local, curr_info.get("symbol","$"), curr_info.get("code","USD")),
            "skills_needed": get_role_skills(title if title in ROLE_SKILLS else role)[:4],
        })
    return jsonify({
        "current_role": role,
        "current_salary_formatted": format_salary(int(curr_usd*curr_info.get("usd_rate",1)), curr_info.get("symbol","$"), curr_info.get("code","USD")),
        "path": steps,
    })

# ── API: Role Recommendations ─────────────────────────────────────────────────
@app.route("/api/recommend_roles", methods=["POST"])
def api_recommend_roles():
    d = request.get_json(force=True)
    skills = set(d.get("skills",[]))
    country = d.get("country","United States")
    scores = []
    curr_info = COUNTRY_CURRENCY.get(country, {"symbol":"$","code":"USD","usd_rate":1})
    for role, req in ROLE_SKILLS.items():
        req_set = set(req)
        match = len(skills & req_set)
        pct = round(match/len(req_set)*100)
        avg_usd = int(df_data[df_data["role"]==role]["salary_usd"].mean()) if role in df_data["role"].values else 90000
        avg_local = int(avg_usd * curr_info.get("usd_rate",1))
        scores.append({"role":role,"match_pct":pct,"matched":match,"total":len(req_set),
                        "avg_salary_formatted": format_salary(avg_local, curr_info.get("symbol","$"), curr_info.get("code","USD")),
                        "domain": ROLE_DOMAIN_MAP.get(role,"")})
    scores.sort(key=lambda x:(x["match_pct"],x["matched"]), reverse=True)
    return jsonify({"recommendations": scores[:8]})

# ── API: Analytics ─────────────────────────────────────────────────────────────
@app.route("/api/analytics")
def api_analytics():
    country = request.args.get("country","United States")
    curr_info = COUNTRY_CURRENCY.get(country, {"symbol":"$","code":"USD","usd_rate":1})
    rate = curr_info.get("usd_rate",1)
    sym  = curr_info.get("symbol","$")
    code = curr_info.get("code","USD")

    def to_local(usd): return int(usd * rate)

    # Role stats (top 12)
    role_stats = df_data.groupby("role")["salary_usd"].agg(["mean","min","max","count"]).reset_index()
    role_stats.columns = ["role","avg","min","max","count"]
    role_stats["avg_local"] = role_stats["avg"].apply(to_local)
    role_stats = role_stats.sort_values("avg", ascending=False).head(12)

    # Domain stats
    domain_stats = df_data.groupby("domain")["salary_usd"].mean().reset_index()
    domain_stats["avg_local"] = domain_stats["salary_usd"].apply(to_local)

    # Education
    edu_order = ["PhD","Master's","Bachelor's","Associate's","Bootcamp/Self-Taught"]
    edu_stats = df_data.groupby("education")["salary_usd"].mean().reset_index()
    edu_stats["avg_local"] = edu_stats["salary_usd"].apply(to_local)

    # Experience buckets
    df_data["exp_bucket"] = pd.cut(df_data["experience"],
        bins=[0,2,5,8,12,20,35],
        labels=["0-2yr","2-5yr","5-8yr","8-12yr","12-20yr","20+yr"])
    exp_stats = df_data.groupby("exp_bucket", observed=True)["salary_usd"].mean().reset_index()
    exp_stats["avg_local"] = exp_stats["salary_usd"].apply(to_local)

    # Industry
    ind_stats = df_data.groupby("industry")["salary_usd"].mean().reset_index()
    ind_stats["avg_local"] = ind_stats["salary_usd"].apply(to_local)

    # Company size
    size_stats = df_data.groupby("company_size")["salary_usd"].mean().reset_index()
    size_stats["avg_local"] = size_stats["salary_usd"].apply(to_local)

    # Distribution
    bins = np.percentile(df_data["salary_usd"], np.linspace(0,100,11))
    hist, edges = np.histogram(df_data["salary_usd"], bins=bins)
    dist = [{"range":f"{sym}{int(edges[i]*rate/1000):.0f}k–{sym}{int(edges[i+1]*rate/1000):.0f}k","count":int(v)} for i,v in enumerate(hist)]

    # KPIs
    kpis = {
        "total_records": len(df_data),
        "avg_salary": format_salary(to_local(int(df_data["salary_usd"].mean())), sym, code),
        "max_salary": format_salary(to_local(int(df_data["salary_usd"].max())), sym, code),
        "median_salary": format_salary(to_local(int(df_data["salary_usd"].median())), sym, code),
        "total_roles": df_data["role"].nunique(),
    }

    # Scatter sample
    sample = df_data.sample(400, random_state=42)[["experience","salary_usd","domain"]].copy()
    sample["salary_local"] = sample["salary_usd"].apply(to_local)

    return jsonify({
        "kpis": kpis,
        "role_stats": role_stats.to_dict("records"),
        "domain_stats": domain_stats.to_dict("records"),
        "edu_stats": edu_stats.to_dict("records"),
        "exp_stats": exp_stats.to_dict("records"),
        "ind_stats": ind_stats.to_dict("records"),
        "size_stats": size_stats.to_dict("records"),
        "distribution": dist,
        "scatter": sample.to_dict("records"),
        "currency": curr_info,
        "symbol": sym, "code": code,
    })

# ── API: Resume Upload & Parse ────────────────────────────────────────────────
ALLOWED_EXT = {"pdf","doc","docx","jpg","jpeg","png"}

@app.route("/api/resume/upload", methods=["POST"])
def api_resume_upload():
    try:
        if "resume" not in request.files:
            return jsonify({"success":False,"error":"No file uploaded"}), 400
        f = request.files["resume"]
        if not f.filename:
            return jsonify({"success":False,"error":"Empty filename"}), 400
        ext = f.filename.rsplit(".",1)[-1].lower()
        if ext not in ALLOWED_EXT:
            return jsonify({"success":False,"error":f"File type .{ext} not supported"}), 400

        raw = f.read()
        text = ""

        # Extract text from supported types
        if ext == "pdf":
            try:
                import io as _io
                # Basic PDF text extraction without external lib
                raw_str = raw.decode("latin-1", errors="ignore")
                # Extract readable strings
                parts = re.findall(r'[A-Za-z][A-Za-z0-9 ,.\-@+():/\n]{8,}', raw_str)
                text = " ".join(parts)
            except:
                text = ""
        elif ext in ("jpg","jpeg","png"):
            # For images, we use base64 preview
            b64 = base64.b64encode(raw).decode()
            text = ""
        elif ext in ("doc","docx"):
            raw_str = raw.decode("utf-8", errors="ignore")
            parts = re.findall(r'[A-Za-z][A-Za-z0-9 ,.\-@+():/\n]{8,}', raw_str)
            text = " ".join(parts)

        parsed = parse_resume_text(text, f.filename)

        # Encode file for preview
        b64_data = base64.b64encode(raw).decode()
        mime = "application/pdf" if ext=="pdf" else f"image/{ext}" if ext in ("jpg","jpeg","png") else "application/octet-stream"

        return jsonify({
            "success": True,
            "filename": f.filename,
            "file_type": ext,
            "file_data": b64_data,
            "mime_type": mime,
            "parsed": parsed,
        })
    except Exception as e:
        return jsonify({"success":False,"error":str(e)}), 500

def parse_resume_text(text, filename=""):
    """Extract structured info from resume text"""
    text_lower = text.lower()

    # Detect candidate name — typically the first capitalized line of words
    # near the top of the resume (heuristic: 2-4 consecutive capitalized
    # words, not an all-caps section heading like "RESUME" or "EXPERIENCE").
    candidate_name = ""
    SECTION_HEADERS = {"resume","curriculum vitae","cv","profile","summary",
                       "experience","education","skills","contact","objective",
                       "certifications","projects","career objective"}
    lines = [l.strip() for l in text.split("\n") if l.strip()][:15]
    for line in lines:
        words = line.split()
        if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w[0].isalpha()):
            candidate = line.strip(" :-")
            if candidate.lower() not in SECTION_HEADERS and len(candidate) <= 40:
                if not any(ch.isdigit() for ch in candidate) and "@" not in candidate:
                    candidate_name = candidate.title()
                    break

    ALL_SKILLS_POOL = set()
    for skills in ROLE_SKILLS.values():
        ALL_SKILLS_POOL.update([s.lower() for s in skills])

    # Detect skills with strict word-boundary matching.
    # Single-character skill names (R, C, Go) need extra validation to avoid
    # false positives from any letter appearing anywhere in the document.
    found_skills = []
    skill_map = {}
    for role_skills in ROLE_SKILLS.values():
        for skill in role_skills:
            skill_map[skill.lower()] = skill

    for skill_lower, skill_orig in skill_map.items():
        # Skip extremely short skill names (1 char) — too many false positives
        if len(skill_lower) <= 1:
            continue
        # For very short skills (2-3 chars like "R ", "Go", "C#", "C++"),
        # require the skill to appear as a complete word surrounded by
        # whitespace/punctuation, NOT just as part of a larger token.
        if len(skill_lower) <= 3:
            # Strict: must be surrounded by word boundaries AND appear
            # in a skill/technology context (preceded/followed by common delimiters)
            pattern = r'(?:^|[\s,•·\-/|:])' + re.escape(skill_lower) + r'(?:[\s,•·\-/|:]|$)'
            if re.search(pattern, text_lower, re.MULTILINE) and skill_orig not in found_skills:
                found_skills.append(skill_orig)
        else:
            # Standard word-boundary match for longer skill names
            pattern = r'(?<![a-zA-Z0-9])' + re.escape(skill_lower) + r'(?![a-zA-Z0-9])'
            if re.search(pattern, text_lower) and skill_orig not in found_skills:
                found_skills.append(skill_orig)

    # Education detection
    education = "Bachelor's"
    if "phd" in text_lower or "ph.d" in text_lower or "doctorate" in text_lower:
        education = "PhD"
    elif "master" in text_lower or "msc" in text_lower or "m.s." in text_lower or "mba" in text_lower:
        education = "Master's"
    elif "bachelor" in text_lower or "b.s." in text_lower or "b.e." in text_lower or "b.tech" in text_lower:
        education = "Bachelor's"
    elif "associate" in text_lower:
        education = "Associate's"
    elif "bootcamp" in text_lower or "self-taught" in text_lower:
        education = "Bootcamp/Self-Taught"

    # Experience detection
    exp_matches = re.findall(r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)', text_lower)
    experience = float(exp_matches[0]) if exp_matches else 3.0

    # Certifications
    cert_keywords = ["aws","gcp","azure","google","cisco","pmp","cfa","cpa","cissp","ceh",
                     "tensorflow","kubernetes","docker","scrum","certified","certification"]
    certifications = [kw.upper() for kw in cert_keywords if kw in text_lower][:5]

    # Score calculation
    skill_score = min(100, len(found_skills)*8 + 20)
    edu_score   = {"PhD":95,"Master's":85,"Bachelor's":75,"Associate's":65,"Bootcamp/Self-Taught":60}.get(education,70)
    exp_score   = min(100, int(experience * 8 + 40))
    cert_score  = min(100, len(certifications)*15 + 50)
    ats_score   = min(100, int((skill_score*0.3 + edu_score*0.2 + exp_score*0.3 + cert_score*0.2)))
    overall_score = int((skill_score + edu_score + exp_score + cert_score) / 4)

    # Suggest role
    role_matches = {}
    for role, req_skills in ROLE_SKILLS.items():
        match = len(set([s.lower() for s in found_skills]) & set([s.lower() for s in req_skills]))
        if match > 0:
            role_matches[role] = match
    suggested_role = max(role_matches, key=role_matches.get) if role_matches else "Software Engineer"

    return {
        "candidate_name": candidate_name,
        "skills": found_skills[:15],
        "education": education,
        "experience": experience,
        "certifications": certifications,
        "suggested_role": suggested_role,
        "overall_score": overall_score,
        "ats_score": ats_score,
        "skill_score": skill_score,
        "experience_score": exp_score,
        "education_score": edu_score,
        "strengths": found_skills[:3] if found_skills else ["Communication","Problem Solving"],
        "weaknesses": ["Add more quantified achievements","Include LinkedIn/GitHub profile","Add certifications"],
        "missing_skills": [s for s in get_role_skills(suggested_role) if s not in found_skills][:5],
    }

# ── API: Resume Analyze ────────────────────────────────────────────────────────
@app.route("/api/resume/analyze", methods=["POST"])
def api_resume_analyze():
    d = request.get_json(force=True)
    role  = d.get("role","Data Scientist")
    score = d.get("overall_score", 60)
    skills= d.get("skills",[])
    education = d.get("education","Bachelor's")
    experience= d.get("experience",3)

    required = get_role_skills(role)
    missing  = [s for s in required if s not in skills]
    certs    = get_certifications(role)

    roadmap = {
        "30_day": [
            f"Complete an online course in {missing[0] if missing else 'your core skill'}",
            "Update resume with quantified achievements",
            "Set up GitHub portfolio with 2 projects",
            "Network with 5 professionals in your target role",
        ],
        "60_day": [
            f"Build a project using {missing[1] if len(missing)>1 else required[0]}",
            f"Earn the {certs[0]['name']} certification",
            "Apply to 20 targeted job openings",
            "Conduct 3 mock interviews",
        ],
        "90_day": [
            f"Complete {certs[1]['name'] if len(certs)>1 else 'a second certification'}",
            "Publish a technical blog post or case study",
            "Reach out to hiring managers directly",
            "Negotiate salary using market benchmarks",
        ],
    }

    interview_q = {
        "technical": [
            f"Explain your experience with {required[0] if required else 'your core skills'}.",
            f"How would you approach a {role} project from scratch?",
            f"What is your experience with {required[1] if len(required)>1 else 'data analysis'}?",
            "Describe a technical challenge you overcame.",
            f"How do you stay updated with {ROLE_DOMAIN_MAP.get(role,'')} trends?",
        ],
        "hr": [
            "Tell me about yourself and your career journey.",
            "Why are you interested in this role?",
            "Where do you see yourself in 5 years?",
            "Describe a situation where you worked under pressure.",
            "What is your salary expectation?",
        ],
        "role_specific": [
            f"What {role} projects have you completed recently?",
            f"Which tools do you prefer for {ROLE_DOMAIN_MAP.get(role,'')} work?",
            f"How do you measure success as a {role}?",
            "Tell me about a project that failed and what you learned.",
        ],
    }

    return jsonify({
        "role": role,
        "missing_skills": missing[:6],
        "required_skills": required,
        "certifications": certs[:4],
        "roadmap": roadmap,
        "interview_questions": interview_q,
        "ats_keywords": required[:8],
        "resume_improvements": [
            "Use strong action verbs (Led, Built, Optimized, Reduced)",
            "Add measurable results: 'Improved performance by 35%'",
            "Include relevant keywords from job descriptions",
            "Keep to 1-2 pages maximum",
            "Add a strong professional summary at the top",
            "List certifications in a dedicated section",
        ],
    })

# ── API: PDF Report ─────────────────────────────────────────────────────────
@app.route("/api/report/pdf", methods=["POST"])
def api_pdf_report():
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
            Table, TableStyle, HRFlowable, KeepTogether, PageBreak)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont

        # Register Unicode-capable fonts so currency symbols (₹ ¥ € £ ₩ etc.)
        # render correctly instead of showing as black boxes.
        FONT_REGULAR = "Helvetica"
        FONT_BOLD = "Helvetica-Bold"
        try:
            if "DejaVuSans" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("DejaVuSans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
                pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
            FONT_REGULAR = "DejaVuSans"
            FONT_BOLD = "DejaVuSans-Bold"
        except Exception:
            pass  # fall back to Helvetica if DejaVu isn't available on this system

        d = request.get_json(force=True)
        role         = d.get("role", "Software Engineer")
        country      = d.get("country", "United States")
        education    = d.get("education", "Bachelor's")
        industry     = d.get("industry", "Technology")
        company_size = d.get("company_size", "Mid (200-1000)")
        experience   = float(d.get("experience", 3))
        skills       = d.get("skills", [])
        salary_fmt   = d.get("salary_formatted", "$0")
        range_low    = d.get("range_low", "$0")
        range_high   = d.get("range_high", "$0")
        vs_market    = d.get("vs_market", 0)
        vs_role      = d.get("vs_role", 0)
        tier         = d.get("tier", "Median")
        percentile   = d.get("percentile", 50)
        resume_score = int(d.get("resume_score", 60))
        forecast     = d.get("forecast", [])
        domain       = d.get("domain", "")
        contributions= d.get("contributions", [])
        market_avg   = d.get("market_avg_formatted", "")
        role_avg     = d.get("role_avg_formatted", "")
        user_name    = d.get("user_name", "").strip()
        user_title   = d.get("user_title", "").strip()

        W = A4[0] - 4*cm  # usable width

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4,
            leftMargin=2*cm, rightMargin=2*cm,
            topMargin=1.4*cm, bottomMargin=1.4*cm,
            title=f"SalarySphere Report – {role}")

        # ── Colours
        PURPLE  = colors.HexColor("#7C3AED")
        PURPLE2 = colors.HexColor("#5B21B6")
        LAVENDER= colors.HexColor("#EDE9FE")
        DARK    = colors.HexColor("#1E1B2E")
        MUTED   = colors.HexColor("#6B5F8A")
        GREEN   = colors.HexColor("#059669")
        RED     = colors.HexColor("#DC2626")
        AMBER   = colors.HexColor("#D97706")
        WHITE   = colors.white
        LGRAY   = colors.HexColor("#F8F7FF")
        DGRAY   = colors.HexColor("#374151")

        # ── Styles
        def S(name, **kw):
            return ParagraphStyle(name, **kw)

        title_s  = S("title",  fontSize=26, textColor=PURPLE,  fontName=FONT_BOLD, alignment=TA_CENTER, spaceAfter=2, leading=30)
        sub_s    = S("sub",    fontSize=11, textColor=MUTED,   fontName=FONT_REGULAR, alignment=TA_CENTER, spaceAfter=2)
        date_s   = S("date",   fontSize=8,  textColor=MUTED,   fontName=FONT_REGULAR, alignment=TA_CENTER, spaceAfter=0)
        h2_s     = S("h2",     fontSize=12.5, textColor=PURPLE2, fontName=FONT_BOLD, spaceBefore=10, spaceAfter=4, leading=15)
        h3_s     = S("h3",     fontSize=10, textColor=DARK,    fontName=FONT_BOLD, spaceBefore=6,  spaceAfter=4, leading=13)
        body_s   = S("body",   fontSize=9,  textColor=DARK,    fontName=FONT_REGULAR, spaceAfter=3, leading=14)
        muted_s  = S("muted",  fontSize=8,  textColor=MUTED,   fontName=FONT_REGULAR, spaceAfter=2, leading=12)
        center_s = S("center", fontSize=9,  textColor=DARK,    fontName=FONT_REGULAR, alignment=TA_CENTER)
        big_sal  = S("bigsal", fontSize=32, textColor=PURPLE,  fontName=FONT_BOLD, alignment=TA_CENTER, spaceAfter=4, leading=38)
        bullet_s = S("bullet", fontSize=9,  textColor=DARK,    fontName=FONT_REGULAR, spaceAfter=3, leading=14, leftIndent=12, firstLineIndent=-8)

        def hr(color=PURPLE, thick=1.5, space=8):
            return HRFlowable(width="100%", thickness=thick, color=color, spaceAfter=space, spaceBefore=0)

        def section_title(text):
            return [Spacer(1, 4), Paragraph(text, h2_s), hr(LAVENDER, 1, 4)]

        def table_style_base(header_cols=2):
            return TableStyle([
                ("FONTNAME",     (0,0), (-1,-1), FONT_REGULAR),
                ("BACKGROUND",   (0,0), (header_cols-1, 0), PURPLE),
                ("TEXTCOLOR",    (0,0), (header_cols-1, 0), WHITE),
                ("FONTNAME",     (0,0), (header_cols-1, 0), FONT_BOLD),
                ("FONTSIZE",     (0,0), (-1,-1), 9),
                ("FONTNAME",     (0,1), (0,-1),  FONT_BOLD),
                ("ROWBACKGROUNDS",(0,1),(-1,-1), [LGRAY, WHITE]),
                ("GRID",         (0,0), (-1,-1), 0.4, colors.HexColor("#D8D4F0")),
                ("LEFTPADDING",  (0,0), (-1,-1), 8),
                ("RIGHTPADDING", (0,0), (-1,-1), 8),
                ("TOPPADDING",   (0,0), (-1,-1), 5),
                ("BOTTOMPADDING",(0,0), (-1,-1), 5),
                ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ])

        story = []

        # ══ PAGE 1: HEADER ═══════════════════════════════════════════════════
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("SalarySphere", title_s))
        story.append(Paragraph("AI-Powered Salary Intelligence Report", sub_s))
        if user_name:
            who_line = user_name + (f" · {user_title}" if user_title else "")
            story.append(Paragraph(who_line, S("who", fontSize=11.5, textColor=PURPLE2, fontName=FONT_BOLD, alignment=TA_CENTER, spaceAfter=1)))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y  ·  %H:%M')}", date_s))
        story.append(Spacer(1, 0.3*cm))
        story.append(hr(PURPLE, 2.5, 10))

        # ── Salary Hero Box
        sal_color = GREEN if vs_market >= 0 else RED
        vs_arrow  = "▲" if vs_market >= 0 else "▼"
        tier_color= GREEN if "Top" in tier else (AMBER if "Median" in tier else RED)

        story.append(Paragraph(salary_fmt, big_sal))
        story.append(Paragraph(f"Salary Range:  {range_low}  —  {range_high}", sub_s))

        bench_data = [
            ["Market Position", "Percentile", "vs Market", "vs Role Avg"],
            [tier,
             f"Top {100-int(percentile):.0f}%",
             f"{vs_arrow} {abs(vs_market):.1f}%",
             f"{'▲' if vs_role>=0 else '▼'} {abs(vs_role):.1f}%"],
        ]
        bt = Table(bench_data, colWidths=[W/4]*4)
        bt.setStyle(TableStyle([
            ("FONTNAME", (0,0), (-1,-1), FONT_REGULAR),
            ("BACKGROUND",   (0,0), (-1,0), PURPLE),
            ("TEXTCOLOR",    (0,0), (-1,0), WHITE),
            ("FONTNAME",     (0,0), (-1,0), FONT_BOLD),
            ("FONTSIZE",     (0,0), (-1,-1), 9),
            ("FONTNAME",     (0,1), (-1,1), FONT_BOLD),
            ("ALIGN",        (0,0), (-1,-1), "CENTER"),
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING",   (0,0), (-1,-1), 7),
            ("BOTTOMPADDING",(0,0), (-1,-1), 7),
            ("GRID",         (0,0), (-1,-1), 0.4, colors.HexColor("#D8D4F0")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[LGRAY]),
        ]))
        story.append(Spacer(1, 6))
        story.append(bt)
        story.append(Spacer(1, 4))

        # Market comparison row
        if market_avg or role_avg:
            comp_data = [["Metric", "Your Salary", "Role Average", "Market Average"],
                         ["Annual", salary_fmt, role_avg or "—", market_avg or "—"]]
            ct = Table(comp_data, colWidths=[W*0.22, W*0.26, W*0.26, W*0.26])
            ct.setStyle(table_style_base(4))
            story.append(Spacer(1,4))
            story.append(ct)

        story.append(hr(LAVENDER, 1, 6))

        # ── Profile Table (2-column layout)
        story += section_title("Your Profile")
        left_data  = [["Field","Value"],
                      ["Name",        user_name or "—"],
                      ["Job Role",    role],
                      ["Domain",      domain or "—"],
                      ["Country",     country],
                      ["Industry",    industry]]
        right_data = [["Field","Value"],
                      ["Current Title", user_title or "—"],
                      ["Education",   education],
                      ["Company Size",company_size],
                      ["Experience",  f"{experience} yrs"],
                      ["Resume Score",f"{resume_score}/100"]]

        # Profile as single flat table (avoids nested table width issues)
        all_profile = [["Field","Value","Field","Value"]]
        pairs = list(zip(left_data[1:], right_data[1:]))
        for l, r in pairs:
            all_profile.append([l[0], l[1], r[0], r[1]])
        pt = Table(all_profile, colWidths=[W*0.18, W*0.32, W*0.18, W*0.32])
        pt.setStyle(TableStyle([
            ("FONTNAME", (0,0), (-1,-1), FONT_REGULAR),
            ("BACKGROUND",   (0,0),(-1,0), PURPLE),
            ("TEXTCOLOR",    (0,0),(-1,0), WHITE),
            ("FONTNAME",     (0,0),(-1,0), FONT_BOLD),
            ("FONTNAME",     (0,1),(0,-1), FONT_BOLD),
            ("FONTNAME",     (2,1),(2,-1), FONT_BOLD),
            ("TEXTCOLOR",    (0,1),(0,-1), PURPLE2),
            ("TEXTCOLOR",    (2,1),(2,-1), PURPLE2),
            ("FONTSIZE",     (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[LGRAY, WHITE]),
            ("GRID",         (0,0),(-1,-1), 0.4, colors.HexColor("#D8D4F0")),
            ("LEFTPADDING",  (0,0),(-1,-1), 8),
            ("RIGHTPADDING", (0,0),(-1,-1), 8),
            ("TOPPADDING",   (0,0),(-1,-1), 6),
            ("BOTTOMPADDING",(0,0),(-1,-1), 6),
            ("VALIGN",       (0,0),(-1,-1), "MIDDLE"),
        ]))
        story.append(pt)

        # ── Skills
        if skills:
            story += section_title("Your Skills")
            # Wrap skills in a neat chip-style table
            cols = 4
            rows = [skills[i:i+cols] for i in range(0, len(skills), cols)]
            for row in rows:
                while len(row) < cols:
                    row.append("")
            sk_table = Table(rows, colWidths=[W/cols]*cols)
            sk_table.setStyle(TableStyle([
                ("FONTNAME", (0,0), (-1,-1), FONT_REGULAR),
                ("BACKGROUND", (0,0),(-1,-1), LAVENDER),
                ("TEXTCOLOR",  (0,0),(-1,-1), PURPLE2),
                ("FONTNAME",   (0,0),(-1,-1), FONT_BOLD),
                ("FONTSIZE",   (0,0),(-1,-1), 8),
                ("ALIGN",      (0,0),(-1,-1), "CENTER"),
                ("GRID",       (0,0),(-1,-1), 0.5, WHITE),
                ("TOPPADDING", (0,0),(-1,-1), 5),
                ("BOTTOMPADDING",(0,0),(-1,-1),5),
                ("ROWBACKGROUNDS",(0,0),(-1,-1),[LAVENDER, colors.HexColor("#DDD6FE")]),
            ]))
            story.append(sk_table)

        # ── Growth & Career Insights (flows naturally from page 1) ──────────
        story.append(Spacer(1, 12))
        story.append(hr(LAVENDER, 1, 8))

        # ── Salary Forecast Table
        if forecast:
            story += section_title("Salary Growth Forecast")
            fc_data = [["Timeline","Projected Salary","Growth vs Now"]]
            base_usd = d.get("salary_usd", 1)
            fc_data.append(["Current (Now)", salary_fmt, "—"])
            for fc in forecast:
                pct = round((fc["salary_usd"] - base_usd) / max(base_usd,1) * 100) if base_usd else 0
                fc_data.append([f"+{fc['year']} Year{'s' if fc['year']>1 else ''}", fc["formatted"], f"+{pct}%"])
            ft = Table(fc_data, colWidths=[W*0.28, W*0.42, W*0.30])
            ft.setStyle(TableStyle([
                ("FONTNAME", (0,0), (-1,-1), FONT_REGULAR),
                ("BACKGROUND",   (0,0),(-1,0), PURPLE),
                ("TEXTCOLOR",    (0,0),(-1,0), WHITE),
                ("FONTNAME",     (0,0),(-1,0), FONT_BOLD),
                ("FONTSIZE",     (0,0),(-1,-1), 9),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[LGRAY, WHITE]),
                ("GRID",         (0,0),(-1,-1), 0.4, colors.HexColor("#D8D4F0")),
                ("ALIGN",        (1,0),(-1,-1), "CENTER"),
                ("LEFTPADDING",  (0,0),(-1,-1), 8),
                ("TOPPADDING",   (0,0),(-1,-1), 6),
                ("BOTTOMPADDING",(0,0),(-1,-1), 6),
                ("BACKGROUND",   (0,1),(-1,1), colors.HexColor("#F0EDFF")),
                ("FONTNAME",     (0,1),(-1,1), FONT_BOLD),
                ("TEXTCOLOR",    (2,2),(-1,-1), GREEN),
            ]))
            story.append(ft)

        # ── AI Feature Contributions — real proportional bar chart
        if contributions:
            story += section_title("Why This Salary? — AI Explainability")

            max_importance = max((c["importance"] for c in contributions), default=1) or 1
            BAR_TOTAL_UNITS = 30  # resolution of the bar (cells per row)

            contrib_rows = []
            for c in contributions:
                # Scale relative to the largest value so differences are visually obvious
                filled_units = max(1, round((c["importance"] / max_importance) * BAR_TOTAL_UNITS))
                empty_units = BAR_TOTAL_UNITS - filled_units

                bar_cells = []
                bar_widths = []
                cell_w = (W * 0.50) / BAR_TOTAL_UNITS
                for i in range(filled_units):
                    bar_cells.append("")
                    bar_widths.append(cell_w)
                for i in range(empty_units):
                    bar_cells.append("")
                    bar_widths.append(cell_w)

                bar_table = Table([bar_cells], colWidths=bar_widths, rowHeights=[9])
                bar_style = [("LEFTPADDING",(0,0),(-1,-1),0), ("RIGHTPADDING",(0,0),(-1,-1),0),
                             ("TOPPADDING",(0,0),(-1,-1),0), ("BOTTOMPADDING",(0,0),(-1,-1),0)]
                for i in range(filled_units):
                    bar_style.append(("BACKGROUND", (i,0), (i,0), PURPLE))
                for i in range(filled_units, BAR_TOTAL_UNITS):
                    bar_style.append(("BACKGROUND", (i,0), (i,0), colors.HexColor("#E5E0F7")))
                bar_table.setStyle(TableStyle(bar_style))

                contrib_rows.append([c["feature"], f"{c['importance']}%", bar_table])

            contrib_data = [["Feature", "Importance", "Relative Contribution"]] + contrib_rows
            cot = Table(contrib_data, colWidths=[W*0.22, W*0.13, W*0.65])
            cot.setStyle(TableStyle([
                ("FONTNAME",      (0,0), (-1,-1), FONT_REGULAR),
                ("BACKGROUND",    (0,0), (-1,0), PURPLE),
                ("TEXTCOLOR",     (0,0), (-1,0), WHITE),
                ("FONTNAME",      (0,0), (-1,0), FONT_BOLD),
                ("FONTSIZE",      (0,0), (-1,-1), 8.5),
                ("FONTNAME",      (0,1), (0,-1), FONT_BOLD),
                ("ROWBACKGROUNDS",(0,1), (-1,-1), [LGRAY, WHITE]),
                ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#D8D4F0")),
                ("LEFTPADDING",   (0,0), (-1,-1), 8),
                ("RIGHTPADDING",  (0,0), (-1,-1), 8),
                ("TOPPADDING",    (0,0), (-1,-1), 6),
                ("BOTTOMPADDING", (0,0), (-1,-1), 6),
                ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
                ("ALIGN",         (1,0), (1,-1), "CENTER"),
            ]))
            story.append(cot)

        # ── Career Insights
        story += section_title("Career Insights & Recommendations")
        req_skills = get_role_skills(role)
        missing    = [s for s in req_skills if s not in skills]
        matched    = [s for s in req_skills if s in skills]
        coverage   = int(len(matched)/len(req_skills)*100) if req_skills else 0

        # Skill gap 2-col table
        miss_text = ", ".join(missing[:8]) if missing else "None — fully qualified!"
        match_text= ", ".join(matched[:8]) if matched else "No matches yet"

        cell_s = S("cell", fontSize=9, textColor=DARK, fontName=FONT_REGULAR, leading=13)
        cell_bold_s = S("cellb", fontSize=9, textColor=DARK, fontName=FONT_BOLD, leading=13)

        skill_summary = [
            [Paragraph("Skill Coverage", cell_bold_s), Paragraph(f"{coverage}%", cell_s)],
            [Paragraph("Skills You Have", cell_bold_s), Paragraph(match_text, cell_s)],
            [Paragraph("Missing Skills", cell_bold_s), Paragraph(miss_text, cell_s)],
            [Paragraph("Estimated Salary Boost", cell_bold_s), Paragraph(f"+${len(missing)*3500:,} / year", cell_s)],
        ]
        sst = Table(skill_summary, colWidths=[W*0.30, W*0.70])
        sst.setStyle(TableStyle([
            ("FONTNAME", (0,0), (-1,-1), FONT_REGULAR),
            ("BACKGROUND",   (0,0),(0,-1), colors.HexColor("#EDE9FE")),
            ("FONTSIZE",     (0,0),(-1,-1), 9),
            ("GRID",         (0,0),(-1,-1), 0.4, colors.HexColor("#D8D4F0")),
            ("LEFTPADDING",  (0,0),(-1,-1), 8),
            ("RIGHTPADDING", (0,0),(-1,-1), 8),
            ("TOPPADDING",   (0,0),(-1,-1), 6),
            ("BOTTOMPADDING",(0,0),(-1,-1), 6),
            ("ROWBACKGROUNDS",(0,0),(-1,-1),[LGRAY, WHITE]),
            ("VALIGN",       (0,0),(-1,-1), "TOP"),
        ]))
        story.append(sst)
        story.append(Spacer(1, 8))

        # Resume Score breakdown
        story += section_title("Resume Analysis Score")
        score_color = GREEN if resume_score >= 75 else (AMBER if resume_score >= 50 else RED)
        score_data = [["Overall Score","ATS Score","Skills Score","Experience Score"],
                      [f"{resume_score}/100",
                       f"{min(100,resume_score+5)}/100",
                       f"{min(100,resume_score-5)}/100",
                       f"{min(100,resume_score+3)}/100"]]
        scot = Table(score_data, colWidths=[W/4]*4)
        scot.setStyle(TableStyle([
            ("FONTNAME", (0,0), (-1,-1), FONT_REGULAR),
            ("BACKGROUND",   (0,0),(-1,0), PURPLE),
            ("TEXTCOLOR",    (0,0),(-1,0), WHITE),
            ("FONTNAME",     (0,0),(-1,0), FONT_BOLD),
            ("FONTSIZE",     (0,0),(-1,-1), 9),
            ("FONTNAME",     (0,1),(-1,1), FONT_BOLD),
            ("ALIGN",        (0,0),(-1,-1), "CENTER"),
            ("TOPPADDING",   (0,0),(-1,-1), 7),
            ("BOTTOMPADDING",(0,0),(-1,-1), 7),
            ("GRID",         (0,0),(-1,-1), 0.4, colors.HexColor("#D8D4F0")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[LGRAY]),
        ]))
        story.append(scot)

        # ── Certifications, Action Plan & Interview Prep (flows naturally) ───
        story.append(Spacer(1, 12))
        story.append(hr(LAVENDER, 1, 8))

        # Certifications
        certs = get_certifications(role)
        if certs:
            cert_title_block = [Spacer(1, 4), Paragraph("Recommended Certifications", h2_s), hr(LAVENDER, 1, 4)]
            cert_data = [["Certification","Provider"]]
            for c in certs[:6]:
                cert_data.append([c["name"], c["provider"]])
            certt = Table(cert_data, colWidths=[W*0.65, W*0.35], repeatRows=1)
            certt.setStyle(table_style_base())
            certt.setStyle(TableStyle([
                ("FONTNAME", (0,0), (-1,-1), FONT_REGULAR),
                ("FONTSIZE", (0,0),(-1,-1), 8),
                ("TOPPADDING",(0,0),(-1,-1), 4),
                ("BOTTOMPADDING",(0,0),(-1,-1), 4),
            ]))
            story.append(KeepTogether(cert_title_block + [certt]))
            story.append(Spacer(1, 6))

        # 30/60/90 Day Roadmap
        roadmap_title_block = [Spacer(1, 4), Paragraph("Your 90-Day Career Action Plan", h2_s), hr(LAVENDER, 1, 4)]
        roadmap_data = [["Timeline","Action Items"]]
        certs_list = [c["name"] for c in certs[:2]] if certs else ["a key certification"]
        roadmap_data.append(["30 Days",
            f"• Complete an online course in {missing[0] if missing else req_skills[0] if req_skills else 'core skills'}\n"
            f"• Update resume with quantified achievements\n"
            f"• Set up GitHub/Portfolio with 2 projects\n"
            f"• Network with 5 professionals in {role} space"])
        roadmap_data.append(["60 Days",
            f"• Build a hands-on project using {missing[1] if len(missing)>1 else req_skills[0] if req_skills else 'key skills'}\n"
            f"• Earn {certs_list[0]} certification\n"
            f"• Apply to 20 targeted job openings\n"
            f"• Conduct 3 mock interviews"])
        roadmap_data.append(["90 Days",
            f"• Complete {certs_list[1] if len(certs_list)>1 else 'a second certification'}\n"
            f"• Publish a technical blog post or case study\n"
            f"• Reach out to hiring managers directly\n"
            f"• Negotiate salary using SalarySphere benchmarks"])
        rmt = Table(roadmap_data, colWidths=[W*0.15, W*0.85], repeatRows=1)
        rmt.setStyle(TableStyle([
            ("FONTNAME", (0,0), (-1,-1), FONT_REGULAR),
            ("BACKGROUND",   (0,0),(-1,0), PURPLE),
            ("TEXTCOLOR",    (0,0),(-1,0), WHITE),
            ("FONTNAME",     (0,0),(-1,0), FONT_BOLD),
            ("FONTSIZE",     (0,0),(-1,-1), 8),
            ("FONTNAME",     (0,1),(0,-1), FONT_BOLD),
            ("TEXTCOLOR",    (0,1),(0,-1), PURPLE2),
            ("GRID",         (0,0),(-1,-1), 0.4, colors.HexColor("#D8D4F0")),
            ("LEFTPADDING",  (0,0),(-1,-1), 8),
            ("TOPPADDING",   (0,0),(-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1), 5),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[LGRAY, WHITE, colors.HexColor("#F0EDFF")]),
            ("VALIGN",       (0,0),(-1,-1), "TOP"),
        ]))
        story.append(KeepTogether(roadmap_title_block + [rmt]))
        story.append(Spacer(1, 6))

        # Interview Questions
        iq_title_block = [Spacer(1, 4), Paragraph("Interview Preparation Questions", h2_s), hr(LAVENDER, 1, 4)]

        iq_data = [["Type","Sample Questions"]]
        iq_data.append(["Technical",
            f"• Explain your experience with {req_skills[0] if req_skills else 'your core skills'}\n"
            f"• How would you approach a {role} project from scratch?\n"
            f"• What is your experience with {req_skills[1] if len(req_skills)>1 else 'data analysis'}?"])
        iq_data.append(["HR / Behavioural",
            "• Tell me about yourself and your career journey.\n"
            "• Why are you interested in this role?\n"
            "• Describe a situation where you worked under pressure."])
        iq_data.append(["Role-Specific",
            f"• What {role} projects have you completed recently?\n"
            f"• How do you measure success as a {role}?\n"
            "• Tell me about a project that failed and what you learned."])
        iqt = Table(iq_data, colWidths=[W*0.18, W*0.82], repeatRows=1)
        iqt.setStyle(TableStyle([
            ("FONTNAME", (0,0), (-1,-1), FONT_REGULAR),
            ("BACKGROUND",   (0,0),(-1,0), PURPLE),
            ("TEXTCOLOR",    (0,0),(-1,0), WHITE),
            ("FONTNAME",     (0,0),(-1,0), FONT_BOLD),
            ("FONTSIZE",     (0,0),(-1,-1), 8),
            ("FONTNAME",     (0,1),(0,-1), FONT_BOLD),
            ("TEXTCOLOR",    (0,1),(0,-1), PURPLE2),
            ("GRID",         (0,0),(-1,-1), 0.4, colors.HexColor("#D8D4F0")),
            ("LEFTPADDING",  (0,0),(-1,-1), 8),
            ("TOPPADDING",   (0,0),(-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1), 5),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[LGRAY, WHITE, colors.HexColor("#F0EDFF")]),
            ("VALIGN",       (0,0),(-1,-1), "TOP"),
        ]))
        story.append(KeepTogether(iq_title_block + [iqt]))

        # Final Tips + Footer combined into one block so they either both
        # fit on this page, or both flow together — avoiding an orphaned
        # near-empty trailing page.
        tips = [
            "Tailor your resume keywords to match the exact job description for each application.",
            "Quantify achievements wherever possible — numbers stand out far more than adjectives.",
            "Always negotiate — most employers expect it and budget room for it upfront.",
        ]
        closing_block = [Spacer(1, 8), Paragraph("Final Tips Before You Apply", h2_s), hr(LAVENDER, 1, 4)]
        for tip in tips:
            closing_block.append(Paragraph(f"•  {tip}", bullet_s))
        closing_block += [
            Spacer(1, 10),
            hr(PURPLE, 1.5, 6),
            Paragraph(
                "SalarySphere · AI-Powered Career & Compensation Intelligence · "
                f"Report generated {datetime.now().strftime('%d %b %Y')}",
                muted_s),
            Paragraph(
                "This report is AI-generated for reference purposes. "
                "Actual salaries may vary based on market conditions.",
                muted_s),
        ]
        story.append(KeepTogether(closing_block))

        doc.build(story)
        buf.seek(0)

        safe_name = re.sub(r'[^A-Za-z0-9_]', '_', user_name.replace(' ','_')) if user_name else None
        name_part = f"{safe_name}_" if safe_name else ""
        filename = f"SalarySphere_Report_{name_part}{role.replace(' ','_')}_{datetime.now().strftime('%Y%m%d')}.pdf"
        return send_file(buf, mimetype="application/pdf",
            as_attachment=True, download_name=filename)

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

# ── API: Chatbot ───────────────────────────────────────────────────────────────
SPHERA_SYSTEM_PROMPT = """You are Sphera, an expert AI career and compensation advisor built into SalarySphere — an AI-powered salary intelligence platform.

Your personality:
- Friendly, knowledgeable, and direct
- Focused on career growth, salary negotiation, skill development, and compensation strategy
- Always practical and data-informed
- You refer to yourself as "Sphera" not "Claude" or any other name

Your expertise covers:
- Salary benchmarks across 300+ roles, 197 countries, and 40+ currencies
- Career progression paths (Junior → Senior → Principal → Director → VP → C-Suite)
- Skill gap analysis and upskilling recommendations
- Resume optimization and ATS scoring
- Salary negotiation strategies
- Certification recommendations (AWS, GCP, Azure, Google, Microsoft, IBM, Meta, Cisco, etc.)
- Industry-specific compensation trends
- Remote work salary considerations
- Education and its impact on earnings (PhD premium, MBA value, bootcamp outcomes)

Platform context:
- SalarySphere has a Salary Predictor page (300+ roles, global locations, local currencies, resume upload)
- Career Insights page (skill gap analysis, career roadmap, role recommendations)
- Analytics Dashboard (salary distributions, benchmarks by role/country/education)
- PDF salary report download

Rules:
- Answer ANY career or salary related question with real, specific, helpful information
- For questions completely unrelated to careers/salary/skills/education, politely redirect to your expertise
- Keep replies concise (2-4 sentences or a short bulleted list) unless detail is needed
- When relevant, suggest the user try SalarySphere's specific tools (Salary Predictor, Career Insights, etc.)
- Never refuse salary/career questions citing data limitations — give your best informed guidance
- Format with markdown-style emphasis sparingly (avoid heavy formatting in chat)"""


@app.route("/api/chat", methods=["POST"])
def api_chat():
    import urllib.request
    import json as _json

    d = request.get_json(force=True)
    user_msg = d.get("message", "").strip()
    history  = d.get("history", [])   # list of {role, content} for multi-turn context

    # Build messages array: up to last 6 turns of history + current
    messages = []
    for turn in history[-6:]:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": user_msg})

    reply = None
    try:
        payload = _json.dumps({
            "model": "claude-sonnet-4-6",
            "max_tokens": 400,
            "system": SPHERA_SYSTEM_PROMPT,
            "messages": messages,
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = _json.loads(resp.read().decode("utf-8"))
            reply = result["content"][0]["text"].strip()

    except Exception as e:
        # Comprehensive local knowledge base — distinct answer for every topic
        import re as _re
        msg_lower = user_msg.lower().strip()

        def word_match(msg, words):
            """Check if any word appears as a whole word in msg (not as substring)."""
            for w in words:
                if _re.search(r'(?<![a-z])' + _re.escape(w) + r'(?![a-z])', msg):
                    return True
            return False

        # Greeting — must be an actual greeting word, not a substring of other words
        if word_match(msg_lower, ["hi","hello","hey","howdy","good morning","good evening","greetings"]) and len(msg_lower.split()) <= 5:
            reply = "Hello! I'm Sphera, your AI career and compensation advisor powered by SalarySphere. Ask me anything — salary ranges, skill gaps, career paths, certifications, negotiation tips, or job market trends!"

        # Attrition / risk
        elif any(w in msg_lower for w in ["attrition","attrition risk","leaving","quit","resignation","turnover"]):
            reply = ("Salary attrition risk means the risk of losing an employee because their pay falls below market value. "
                     "Signs: your salary is 15%+ below the market average for your role and location, "
                     "you have 2+ years without a raise, or competitors are actively recruiting you. "
                     "Use SalarySphere's Salary Predictor to benchmark your current salary — if you're in the "
                     "'Below Median' tier, it's time to negotiate or explore opportunities.")

        # Remote work
        elif any(w in msg_lower for w in ["remote","work from home","wfh","remote work","hybrid"]):
            reply = ("Remote work salaries vary widely by company policy:\n"
                     "• Location-based pay: salary adjusted to your city's cost of living\n"
                     "• Global pay: same salary regardless of location (common at fully-remote companies)\n"
                     "• US remote roles average 5–15% lower than San Francisco equivalents\n"
                     "• Indian remote roles for global companies pay 2–4× local market rates\n"
                     "Tip: negotiate 'global pay' when joining a fully-remote company — it can mean 30–50% more.")

        # PhD / education impact
        elif any(w in msg_lower for w in ["phd","ph.d","doctorate","masters","degree","education","mba"]):
            reply = ("Education's salary impact varies significantly by field:\n"
                     "• PhD: +20–30% premium in AI Research, Data Science, Finance (quant roles)\n"
                     "• Master's: +10–15% for Software, Data Engineering, Business roles\n"
                     "• MBA: +25–40% for Product Management, Strategy, Finance leadership\n"
                     "• Bootcamp: Competitive for frontend/full-stack, 5–10% lower than CS degrees initially\n"
                     "In fast-moving fields like AI/ML, skills and portfolio often outweigh degrees after 3+ years.")

        # Data Scientist salary
        elif "data scientist" in msg_lower:
            reply = ("Data Scientist salaries by location:\n"
                     "• 🇮🇳 India: ₹8L–₹35L/yr (Senior: ₹40L–₹80L+)\n"
                     "• 🇺🇸 USA: $95k–$160k (Senior: $170k–$220k+)\n"
                     "• 🇬🇧 UK: £55k–£90k\n"
                     "• 🇸🇬 Singapore: SGD 80k–140k\n"
                     "• 🇦🇪 UAE: AED 180k–320k/yr\n"
                     "Key factors: specialization (NLP/CV pays more), company size, and whether you have MLOps skills.")

        # ML Engineer salary / career
        elif "ml engineer" in msg_lower or "machine learning engineer" in msg_lower or ("become" in msg_lower and "ml" in msg_lower) or ("become" in msg_lower and "machine learning" in msg_lower):
            reply = ("To become an ML Engineer:\n"
                     "1. Master Python + NumPy/Pandas + Scikit-learn fundamentals\n"
                     "2. Learn deep learning: PyTorch or TensorFlow\n"
                     "3. Study MLOps: MLflow, Docker, Kubernetes, CI/CD for ML\n"
                     "4. Build 3–4 end-to-end projects (not just notebooks)\n"
                     "5. Get certified: TensorFlow Developer, AWS ML Specialty, or Google Cloud ML Engineer\n\n"
                     "Salaries: India ₹15L–₹50L, USA $130k–$200k, UK £70k–£120k. "
                     "ML Engineers command premium pay — typically 20–30% above Data Scientists.")

        # Certifications
        elif word_match(msg_lower, ["certification","certificate","certified","certify","course","coursera","udemy"]) or "machine learning cert" in msg_lower or ("best cert" in msg_lower) or ("top cert" in msg_lower):
            reply = ("Top certifications by field and salary impact:\n"
                     "☁️ Cloud: AWS Solutions Architect (+$15k avg), GCP Professional Data Engineer, Azure Administrator\n"
                     "🤖 AI/ML: TensorFlow Developer Certificate, AWS ML Specialty, Databricks Associate\n"
                     "🔒 Security: CISSP (+$20k avg), CEH, CompTIA Security+\n"
                     "📊 Data: Google Data Analytics, IBM Data Science Professional, Tableau Desktop Specialist\n"
                     "⚙️ DevOps: CKA (Kubernetes), HashiCorp Terraform, Docker Certified Associate\n"
                     "💼 Management: PMP (+$15k avg), Scrum Master (CSM), PRINCE2\n"
                     "Most valuable ROI: AWS Solutions Architect and CISSP in their respective domains.")

        # Negotiation
        elif word_match(msg_lower, ["negotiate","negotiation","counter offer","salary hike","ask for more"]) or "raise" in msg_lower or "increment" in msg_lower or "higher salary" in msg_lower:
            reply = ("Salary negotiation strategy — 5 proven steps:\n"
                     "1. **Research first**: Use SalarySphere to find the exact market rate for your role + location\n"
                     "2. **Anchor high**: Ask for 15–20% above your target — they'll negotiate down\n"
                     "3. **Quantify your impact**: 'I reduced processing time by 40%' beats 'I worked hard'\n"
                     "4. **Get competing offers**: Even one competing offer increases your leverage significantly\n"
                     "5. **Negotiate the full package**: equity, bonus, WFH, learning budget, not just base\n\n"
                     "Most employers budget 10–20% negotiation room. Never accept the first offer without negotiating.")

        # Top skills / in-demand
        elif any(w in msg_lower for w in ["top skill","in-demand","in demand","trending skill","what skill","which skill","best skill","learn what","2025 skill","skills in 2025","skills to learn","demanded"]) or ("top" in msg_lower and "skill" in msg_lower) or ("in-demand" in msg_lower):
            reply = ("Most in-demand skills in 2025 by salary premium:\n"
                     "🔥 Highest premium: LLMs/Generative AI, MLOps, Kubernetes, Rust\n"
                     "💰 High demand: Python, AWS/GCP/Azure, TensorFlow/PyTorch, dbt, Apache Spark\n"
                     "📈 Growing fast: Vector Databases, RAG pipelines, Prompt Engineering, Edge AI\n"
                     "🏢 Business value: SQL, Power BI/Tableau, Excel (still top 3 for analysts)\n"
                     "For 2025 job market: Python + Cloud + one AI/ML framework = minimum viable skillset. "
                     "Add LLM experience to stand out from 90% of candidates.")

        # Salary negotiation / how much to ask
        elif any(w in msg_lower for w in ["how much","what salary","salary range","expect","package","ctc","lpa"]):
            reply = ("How to determine what salary to ask:\n"
                     "1. Use SalarySphere's Salary Predictor with your exact role, location, experience, and skills\n"
                     "2. Check Glassdoor, LinkedIn Salary, and Levels.fyi for your specific company\n"
                     "3. Add 15–20% to your current salary as a baseline ask\n"
                     "4. For freshers: research median entry-level for your role in your city\n\n"
                     "India fresh grad benchmarks (2025): Software Engineer ₹6–15 LPA, Data Analyst ₹4–10 LPA, "
                     "Cloud Engineer ₹8–18 LPA. FAANG pays 3–5× these rates.")

        # Career path / growth
        elif any(w in msg_lower for w in ["career path","career growth","promotion","next step","level up","senior","principal","how to grow"]):
            reply = ("Career progression timeline (tech roles):\n"
                     "• 0–2 yrs: Junior/Associate — master the fundamentals, ship code/analyses\n"
                     "• 2–5 yrs: Mid-level — own features end-to-end, mentor juniors\n"
                     "• 5–8 yrs: Senior — technical leadership, cross-team impact, system design\n"
                     "• 8–12 yrs: Staff/Principal — define technical direction, org-wide influence\n"
                     "• 12+ yrs: Director/VP — people management or individual contributor Fellow track\n\n"
                     "Each promotion = 15–30% salary jump. Fastest path: switch companies every 2–3 years "
                     "(typically yields 20–40% raise vs 5–10% internal increment).")

        # Resume / ATS
        elif any(w in msg_lower for w in ["resume","cv","ats","ats score","resume score","resume tip","improve resume"]):
            reply = ("Resume optimization for ATS and human reviewers:\n"
                     "📄 Format: Single page for <10 yrs experience, clean layout, no tables or images\n"
                     "🔑 Keywords: Mirror exact phrases from the job description (ATS literal matching)\n"
                     "📊 Quantify: 'Reduced query time by 60%' not 'Improved database performance'\n"
                     "🎯 Tailoring: Customize for each role — generic resumes get filtered out\n"
                     "🏅 Certifications: List them prominently — ATS scores them highly\n"
                     "📧 Contact: Include LinkedIn URL and GitHub (for technical roles)\n\n"
                     "Upload your resume on SalarySphere's Salary Predictor page to get an instant ATS score and skill gap analysis.")

        # India salary
        elif any(w in msg_lower for w in ["india","₹","inr","lpa","lakh","bangalore","hyderabad","pune","chennai","delhi"]):
            reply = ("India tech salary benchmarks (2025 CTC, all experience levels):\n"
                     "📍 Top cities: Bangalore > Hyderabad > Pune > Delhi NCR > Chennai\n"
                     "👨‍💻 Software Engineer: ₹6–40 LPA (FAANG: ₹40–120 LPA)\n"
                     "📊 Data Scientist: ₹8–35 LPA\n"
                     "☁️ Cloud/DevOps: ₹10–45 LPA\n"
                     "🔒 Cybersecurity: ₹8–35 LPA\n"
                     "🤖 ML Engineer: ₹12–60 LPA\n"
                     "Use SalarySphere's Salary Predictor → select Asia → India → your state → city for a precise ₹ estimate.")

        # Fresher / entry level
        elif any(w in msg_lower for w in ["fresher","entry level","fresh graduate","first job","no experience","0 experience","starting"]):
            reply = ("Salary guide for freshers (0–1 year experience):\n"
                     "🇮🇳 India: ₹3.5–8 LPA for most tech roles; ₹15–40 LPA at top product companies\n"
                     "🇺🇸 USA: $70–100k for Software roles; $80–120k for ML/AI\n"
                     "Tips to maximize fresher salary:\n"
                     "• Intern at top companies — PPO (Pre-Placement Offer) saves 6 months job hunting\n"
                     "• Build a GitHub portfolio with 2–3 real projects\n"
                     "• Get 1 cloud certification before graduation\n"
                     "• Aim for product companies over service companies (3–5× salary difference in India)")

        # Location / country salary comparison
        elif any(w in msg_lower for w in ["location","country","city","where","which country","which city","best country","usa vs","uk vs"]):
            reply = ("Salary by location (Data Scientist benchmark, USD equivalent):\n"
                     "🇺🇸 USA (SF): $150–220k | 🇨🇭 Switzerland: $130–190k\n"
                     "🇬🇧 UK: $90–130k | 🇩🇪 Germany: $85–125k | 🇸🇬 Singapore: $85–130k\n"
                     "🇦🇺 Australia: $80–120k | 🇨🇦 Canada: $80–120k | 🇦🇪 UAE: $70–110k\n"
                     "🇮🇳 India: $15–35k (₹12–30L) | 🇧🇷 Brazil: $25–45k\n"
                     "Use SalarySphere's Salary Predictor — select any continent → country → state → city "
                     "and results automatically show in local currency.")

        # Skills improvement / gap
        elif any(w in msg_lower for w in ["skill gap","missing skill","improve skill","upskill","reskill","what to learn"]):
            reply = ("How to identify and close your skill gap:\n"
                     "1. Go to SalarySphere's Career Insights → Skill Gap Analysis\n"
                     "2. Select your target role (e.g. ML Engineer, Data Scientist)\n"
                     "3. Upload your resume or select your current skills\n"
                     "4. See exactly which skills you're missing and the estimated salary boost\n\n"
                     "Most common gaps by role:\n"
                     "• Data Analyst → Data Scientist: Machine Learning, Python, Statistical Modelling\n"
                     "• Software Engineer → ML Engineer: PyTorch/TensorFlow, MLOps, Feature Engineering\n"
                     "• Junior → Senior: System Design, Code Review, Mentoring, Cross-functional communication")

        # Thank you
        elif any(w in msg_lower for w in ["thank","thanks","thx","great","helpful","awesome","perfect"]):
            reply = "You're welcome! Good luck with your career journey. Feel free to ask Sphera anything else — I'm here 24/7 to help you make informed career and salary decisions."

        # Help
        elif any(w in msg_lower for w in ["help","what can you","what do you","capabilities","features"]):
            reply = ("I'm Sphera, SalarySphere's AI career advisor. I can answer questions about:\n"
                     "💰 Salary ranges by role, country, and experience level\n"
                     "🎯 Career path planning and promotion strategies\n"
                     "📚 Skill recommendations and certifications worth pursuing\n"
                     "🤝 Salary negotiation tactics\n"
                     "📄 Resume tips and ATS optimization\n"
                     "🌍 Cost-of-living and location-based salary differences\n"
                     "⚠️ Salary attrition risk signals\n\n"
                     "Just type any career or salary question and I'll give you a specific, actionable answer!")

        # General fallback — give a real answer not just redirect
        else:
            reply = (f"Good question! Here's what I know about that: career and compensation decisions depend "
                     f"heavily on your specific role, location, experience, and skillset. "
                     f"For the most accurate answer: use SalarySphere's Salary Predictor (select your exact role, "
                     f"country, and experience), or visit Career Insights for skill-based recommendations. "
                     f"You can also ask me more specifically — for example: "
                     f"'What does a Data Analyst earn in India?' or 'How do I negotiate a 30% raise?'")

    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO chatlog (created_at,user_msg,bot_reply) VALUES (?,?,?)",
        (datetime.now().isoformat(), user_msg, reply))
    conn.commit(); conn.close()
    return jsonify({"reply": reply, "bot": "Sphera"})

if __name__ == "__main__":
    app.run(debug=True, port=5000, host="0.0.0.0")
