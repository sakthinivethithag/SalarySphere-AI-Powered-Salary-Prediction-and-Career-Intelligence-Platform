# SalarySphere v2 – Enterprise Career & Compensation Intelligence Platform

## Quick Start

```bash
cd salarysphere2

# 1. Create virtual environment (Python 3.11 recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train ML models (run once)
python models/train_models.py

# 4. Start the app
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## Features

| Feature | Details |
|---|---|
| **300+ Job Roles** | 15 domains: Software, AI/ML, Cloud, Cybersecurity, Finance, Healthcare, HR, Legal, IoT, Marketing, Sales, Design, Product, Education |
| **Global Locations** | Cascading: Continent → Country → State → City across 50+ countries |
| **Local Currencies** | Auto-converts to 40+ currencies (INR, USD, GBP, EUR, AED, SGD, AUD, CAD, JPY…) |
| **Salary Predictor** | Gradient Boosting model, R²=0.795, 8,000 training records |
| **Salary Forecast** | 1–10 year projections in local currency |
| **Skill Gap Analyzer** | Missing skills, coverage %, salary boost estimate |
| **Career Path Roadmap** | Full progression timeline with salary at each milestone |
| **Role Recommendations** | Skill-to-role matching with % fit score |
| **Resume Upload** | PDF/DOC/DOCX/JPG/PNG — auto-parses skills, education, experience |
| **Resume Analyzer** | Score 0–100, ATS score, skill score, strengths, weaknesses |
| **PDF Report** | Downloadable salary report with profile, forecast, career insights |
| **Learning Roadmap** | 30/60/90-day plans per role |
| **Interview Prep** | Technical, HR, and role-specific questions |
| **Certification Guide** | Google, AWS, Microsoft, IBM, Meta recommendations per role |
| **AI Chatbot** | Career Q&A assistant with HR knowledge base |
| **Analytics Dashboard** | 8 interactive charts with country/currency filter |
| **Dark/Light Mode** | Full theme toggle |

## Project Structure

```
salarysphere2/
├── app.py                    # Flask backend + all API routes
├── requirements.txt
├── salarysphere.db              # SQLite (auto-created on first run)
├── data/
│   └── master_data.py        # 300+ roles, skills, locations, currencies
├── models/
│   ├── train_models.py       # Training pipeline
│   ├── best_model.pkl        # Deployed Gradient Boosting model
│   ├── le_*.pkl              # Label encoders
│   ├── meta.json             # Model metadata
│   └── hr_dataset.csv        # 8,000-record training dataset
├── templates/
│   ├── base.html             # Nav + footer + theme toggle
│   ├── index.html            # Home page
│   ├── predict.html          # Salary predictor + resume upload
│   ├── analytics.html        # HR analytics dashboard
│   ├── career.html           # Career insights (4 tabs)
│   └── chatbot.html          # AI assistant
└── static/
    ├── css/main.css          # Complete design system (dark/light)
    └── js/main.js            # Chart.js defaults + utilities
```

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/predict` | Salary prediction with currency conversion |
| POST | `/api/skillgap` | Skill gap analysis for target role |
| POST | `/api/career_path` | Career progression roadmap |
| POST | `/api/recommend_roles` | Role matching by skills |
| POST | `/api/resume/upload` | Resume upload & parsing |
| POST | `/api/resume/analyze` | Detailed resume analysis |
| POST | `/api/report/pdf` | Generate & download PDF report |
| GET  | `/api/analytics` | Full dashboard data (with `?country=X`) |
| POST | `/api/chat` | AI chatbot response |
| GET  | `/api/location/continents` | List all continents |
| GET  | `/api/location/countries/<continent>` | Countries in continent |
| GET  | `/api/location/states/<continent>/<country>` | States/provinces |
| GET  | `/api/location/cities/<continent>/<country>/<state>` | Cities |
| GET  | `/api/location/currency/<country>` | Currency info for country |
| GET  | `/api/role/skills/<role>` | Skills for a job role |

## ML Model

| Metric | Value |
|---|---|
| Algorithm | Gradient Boosting Regressor |
| Training Records | 8,000 |
| R² Score | 0.795 |
| MAE | ~$17,385 |
| RMSE | ~$24,150 |
| Features | Role, Domain, Country, Education, Industry, Company Size, Experience, Skills, Certifications, Resume Score |
