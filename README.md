# SalarySphere – AI-Powered Salary Prediction and Career Intelligence Platform

## Overview

SalarySphere is an intelligent career and compensation analysis platform developed using Python, Flask, and Machine Learning. It helps users estimate their potential salaries, understand skill requirements, evaluate resumes, explore career opportunities, and analyze global salary trends.

The platform uses a Gradient Boosting Regression model to predict salaries based on multiple factors, including job role, experience, education, industry, company size, location, skills, certifications, and resume score.

## Key Features

- **AI Salary Prediction:** Predicts estimated salaries based on professional and career-related inputs.
- **Global Salary Insights:** Supports salary exploration across 50+ countries with local currency mapping.
- **Multi-Currency Support:** Provides currency conversion for 40+ currencies.
- **Skill Gap Analysis:** Identifies missing skills, skill coverage, and high-value skills for selected job roles.
- **Career Path Roadmap:** Provides career progression timelines and estimated salary growth.
- **Role Recommendations:** Matches user skills with suitable job roles and displays fit scores.
- **Resume Analyzer:** Supports resume uploads in PDF, DOC, DOCX, JPG, and PNG formats.
- **Resume Evaluation:** Generates resume scores, ATS scores, skill scores, strengths, and improvement suggestions.
- **Learning Roadmap:** Provides structured 30/60/90-day learning plans.
- **Interview Preparation:** Provides technical, HR, and role-specific interview questions.
- **Certification Recommendations:** Suggests relevant certifications based on career roles.
- **HR Analytics Dashboard:** Visualizes salary distributions, experience-based salary trends, education impact, industry comparisons, and domain-wise insights.
- **AI Career Assistant:** Provides career-related question-and-answer support.
- **PDF Report Generation:** Generates downloadable salary and career analysis reports.
- **Dark and Light Themes:** Supports theme switching for improved user experience.

## Technology Stack

**Frontend:**
- HTML5
- CSS3
- JavaScript
- Chart.js

**Backend:**
- Python
- Flask

**Machine Learning and Data Processing:**
- Scikit-learn
- Pandas
- NumPy
- Gradient Boosting Regressor
- Joblib

**Visualization and Reporting:**
- Matplotlib
- Seaborn
- ReportLab

**Database:**
- SQLite

## Machine Learning Model

- Algorithm: Gradient Boosting Regressor
- Training Dataset: 8,000 records (as documented in the project)
- Prediction Type: Regression
- Input Features: Job Role, Domain, Country, Education, Industry, Company Size, Experience, Number of Skills, Certifications, and Resume Score.

## Application Modules

1. Home Dashboard
2. Salary Prediction
3. Resume Analyzer
4. HR Analytics Dashboard
5. Skill Gap Analysis
6. Career Path Roadmap
7. Job Role Recommendations
8. AI Career Assistant
9. Learning and Certification Recommendations
10. Interview Preparation

## Installation and Execution

1. Clone the repository.
2. Navigate to the project directory.
3. Create and activate a Python virtual environment.
4. Install the required dependencies.
5. Run the Flask application.

```bash
git clone <your-github-repository-url>
cd skillsync2

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
python app.py
```

Open the following URL in your browser:

http://127.0.0.1:5000

## Project Objective

The main objective of SalarySphere is to combine salary prediction, career analytics, resume evaluation, and personalized career guidance into a unified platform that helps individuals make informed career decisions.

## Project Status

Developed as an integrated Machine Learning and Web Development project.
