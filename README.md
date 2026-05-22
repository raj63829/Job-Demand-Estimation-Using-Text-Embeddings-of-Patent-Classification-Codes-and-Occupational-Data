# Job Demand Prediction System
### Patent-Based ML Application — College Final Year Project

A full-stack Django web application that predicts future job demand using patent classification codes and occupational data. Trains 6 ML classifiers and provides rich data visualizations.

---

## Features

| Module | Description |
|---|---|
| **Authentication** | Register / Login / Profile with Django auth |
| **Dataset Management** | Browse 60k records, search, filter, paginate, delete |
| **CSV Import** | One-click import via web UI or `python manage.py import_csv` |
| **ML Training** | Train 6 classifiers: Logistic Regression, Decision Tree, Random Forest, KNN, Gradient Boosting, SVM |
| **Model Metrics** | Accuracy, Precision, Recall, F1-Score per model |
| **Confusion Matrices** | Visual confusion matrix for every model |
| **Model Comparison** | Bar chart + line graph comparing all models |
| **Feature Importance** | Random Forest feature ranking |
| **Prediction Interface** | Input form → High/Low Demand + confidence % |
| **Dashboard** | KPI cards, 6 data-viz charts (pie, bar, line, histogram) |
| **Analytics Page** | Tech domain stats table, salary ranges, YoY trends |

---

## Quick Start

### 1. Clone / extract the project
```bash
cd job_demand_project
```

### 2. Create virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Place the dataset
Copy `job_demand_estimation_dataset_60k.csv` into the `datasets/` folder:
```
job_demand_project/
  datasets/
    job_demand_estimation_dataset_60k.csv   ← here
```

### 5. Run setup (migrations + superuser + CSV import)
```bash
bash setup.sh
# — OR run each step manually:
python manage.py makemigrations
python manage.py migrate
python manage.py import_csv
python manage.py createsuperuser
```

### 6. Start the server
```bash
python manage.py runserver
```
Open **http://127.0.0.1:8000** in your browser.

Default admin credentials (if you used setup.sh): `admin` / `admin123`

---

## Project Structure

```
job_demand_project/
├── manage.py
├── requirements.txt
├── setup.sh
├── datasets/                        ← place CSV here
├── media/ml_models/                 ← saved ML models (auto-created)
│
├── job_demand_project/
│   ├── settings.py
│   └── urls.py
│
├── accounts/                        ← Login, Register, Profile
│   ├── models.py  (UserProfile)
│   └── views.py
│
├── dataset_app/                     ← CSV import, browse, search
│   ├── models.py  (JobDemandData)
│   ├── views.py
│   └── management/commands/import_csv.py
│
├── prediction_app/                  ← ML training + prediction
│   ├── ml_model.py   (all ML logic + charts)
│   └── views.py
│
├── dashboard/                       ← KPI dashboard + analytics
│   └── views.py
│
└── templates/
    ├── base.html
    ├── accounts/  (login, register, profile)
    ├── dataset_app/  (list, detail, import)
    ├── prediction_app/  (train, train_results, predict)
    └── dashboard/  (home, analytics)
```

---

## Machine Learning Details

### Target Variable
Binary classification: `estimated_job_demand_score ≥ median → High Demand (1), else Low Demand (0)`

### Features (9)
- `embedding_similarity` – cosine similarity between CPC and job text
- `yearly_patent_frequency` – patent activity signal
- `employment_growth_rate` – BLS-style growth rate
- `average_salary_usd` – compensation level
- `patent_year` – temporal trend
- `required_education` (label-encoded)
- `country_region` (label-encoded)
- `technology_domain` (label-encoded)
- `job_relevance_type` (label-encoded)

### Models Trained
| Model | Notes |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Decision Tree | Interpretable tree-based |
| Random Forest | Ensemble, used for predictions |
| KNN (k=5) | Distance-based |
| Gradient Boosting | Sequential ensemble |
| SVM (RBF kernel) | Margin-based |

### Workflow
```
CSV Dataset → Feature Engineering → Train/Test Split (80/20)
           → StandardScaler → Train 6 Models
           → Evaluate (Accuracy, Precision, Recall, F1, Confusion Matrix)
           → Save Best Model (Random Forest) → Serve via Prediction UI
```

---

## Technologies Used

| Layer | Tech |
|---|---|
| Backend | Django 5.0 |
| Frontend | Bootstrap 5.3, Font Awesome 6 |
| ML | scikit-learn 1.4 |
| Data | Pandas, NumPy |
| Charts | Matplotlib, Seaborn |
| Database | SQLite (default) |
| Model Persistence | joblib |

---

## Screenshots Tour

1. **Login** → clean gradient auth screen
2. **Dashboard** → KPI cards + 6 charts (pie, bars, line, histogram)
3. **Dataset Browser** → paginated table with search + multi-filter
4. **Train Models** → one-click training with progress indicator
5. **Training Results** → metrics table, 6 confusion matrices, comparison charts, feature importance
6. **Prediction** → form → prediction badge with confidence bar
7. **Analytics** → domain stats table + YoY trends

---

## Admin Panel
Access Django Admin at `/admin/` with the superuser credentials.
