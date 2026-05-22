"""
Machine Learning Engine for Job Demand Prediction.
Trains and evaluates multiple ML models on the dataset.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import io
import base64
import os
import joblib
import time

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_squared_error, r2_score
)
from django.conf import settings

# ── Colour palette ──────────────────────────────────────────────────────────
COLORS = ['#4F46E5', '#7C3AED', '#EC4899', '#F59E0B', '#10B981',
          '#3B82F6', '#EF4444', '#8B5CF6']

sns.set_theme(style='whitegrid', palette='husl')


def _fig_to_base64(fig):
    """Convert a matplotlib figure to a base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return encoded


def load_and_prepare_data():
    """Load CSV and engineer features for classification."""
    csv_path = settings.DATASET_PATH
    df = pd.read_csv(csv_path)

    # Create binary target: High Demand (1) vs Low Demand (0)
    threshold = df['estimated_job_demand_score'].median()
    df['demand_label'] = (df['estimated_job_demand_score'] >= threshold).astype(int)

    # Encode categorical features
    le_edu = LabelEncoder()
    le_country = LabelEncoder()
    le_tech = LabelEncoder()
    le_relevance = LabelEncoder()

    df['edu_enc'] = le_edu.fit_transform(df['required_education'])
    df['country_enc'] = le_country.fit_transform(df['country_region'])
    df['tech_enc'] = le_tech.fit_transform(df['technology_domain'])
    df['relevance_enc'] = le_relevance.fit_transform(df['job_relevance_type'])

    features = [
        'embedding_similarity',
        'yearly_patent_frequency',
        'employment_growth_rate',
        'average_salary_usd',
        'patent_year',
        'edu_enc',
        'country_enc',
        'tech_enc',
        'relevance_enc',
    ]

    X = df[features].fillna(0)
    y = df['demand_label']

    return X, y, features, df


def _sample_training_data(X_train, y_train, max_rows=12000):
    if len(X_train) <= max_rows:
        return X_train, y_train
    X_sample, _, y_sample, _ = train_test_split(
        X_train,
        y_train,
        train_size=max_rows,
        random_state=42,
        stratify=y_train,
    )
    return X_sample, y_sample


def _prediction_confidence(model, model_input, prediction):
    if hasattr(model, 'predict_proba'):
        probability = model.predict_proba(model_input)[0]
        return float(round(max(probability) * 100, 2))

    if hasattr(model, 'decision_function'):
        score = np.ravel(model.decision_function(model_input))[0]
        probability = 1 / (1 + np.exp(-score))
        confidence = probability if prediction == 1 else 1 - probability
        return float(round(confidence * 100, 2))

    return None


def train_all_models(progress_callback=None):
    """Train multiple classifiers and return their metrics."""
    X, y, features, df = load_and_prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=8, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=80, random_state=42),
        'SVM': SVC(kernel='linear', random_state=42),
    }
    sampled_models = {'KNN', 'SVM'}
    scaled_models = {'Logistic Regression', 'KNN', 'SVM'}

    results = {}
    for name, model in models.items():
        start = time.perf_counter()
        if progress_callback:
            progress_callback(f'Starting {name}')

        use_scaled = name in scaled_models
        Xtr = X_train_scaled if use_scaled else X_train
        Xte = X_test_scaled if use_scaled else X_test
        ytr = y_train

        if name in sampled_models:
            Xtr, ytr = _sample_training_data(Xtr, y_train)

        model.fit(Xtr, ytr)
        y_pred = model.predict(Xte)
        elapsed = round(time.perf_counter() - start, 2)

        results[name] = {
            'model': model,
            'accuracy': round(accuracy_score(y_test, y_pred) * 100, 2),
            'precision': round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
            'recall': round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
            'f1': round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'y_test': y_test.tolist(),
            'y_pred': y_pred.tolist(),
            'class_report': classification_report(y_test, y_pred, output_dict=True),
            'training_seconds': elapsed,
        }

        if progress_callback:
            progress_callback(f'Finished {name} in {elapsed}s')

    best_model_name = max(results, key=lambda model_name: results[model_name]['accuracy'])
    model_dir = settings.ML_MODELS_DIR
    joblib.dump(results[best_model_name]['model'], os.path.join(model_dir, 'best_model.pkl'))
    joblib.dump(scaler if best_model_name in scaled_models else None, os.path.join(model_dir, 'scaler.pkl'))
    joblib.dump(features, os.path.join(model_dir, 'features.pkl'))
    joblib.dump(best_model_name, os.path.join(model_dir, 'model_name.pkl'))

    if progress_callback:
        progress_callback(f'Saved {best_model_name} as best_model.pkl')

    return results, X_test, y_test, features, df


# ─── Chart generators ────────────────────────────────────────────────────────

def plot_confusion_matrix(cm_data, model_name):
    """Render a styled confusion matrix."""
    cm = np.array(cm_data)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Low Demand', 'High Demand'],
        yticklabels=['Low Demand', 'High Demand'],
        ax=ax, linewidths=0.5, linecolor='white',
        annot_kws={'size': 14, 'weight': 'bold'},
    )
    ax.set_title(f'Confusion Matrix\n{model_name}', fontsize=13, pad=12)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_model_comparison_bar(results):
    """Bar chart comparing all models across 4 metrics."""
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    model_names = list(results.keys())

    x = np.arange(len(model_names))
    width = 0.18
    fig, ax = plt.subplots(figsize=(13, 6))

    for i, (metric, label) in enumerate(zip(metrics, labels)):
        vals = [results[m][metric] for m in model_names]
        bars = ax.bar(x + i * width, vals, width, label=label, color=COLORS[i], alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=7.5)

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, pad=14)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, rotation=15, ha='right')
    ax.set_ylim(0, 110)
    ax.legend(loc='upper right')
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.0f%%'))
    ax.grid(axis='y', alpha=0.4)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_model_comparison_line(results):
    """Line graph of all metrics per model."""
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    model_names = list(results.keys())

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        vals = [results[m][metric] for m in model_names]
        ax.plot(model_names, vals, marker='o', linewidth=2.5,
                label=label, color=COLORS[i], markersize=7)

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Model Performance Trends', fontsize=14, pad=14)
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(alpha=0.4)
    plt.xticks(rotation=15, ha='right')
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_feature_importance(results):
    """Feature importance from Random Forest."""
    rf = results.get('Random Forest', {}).get('model')
    if rf is None:
        return None

    _, _, features, _ = load_and_prepare_data()
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        range(len(importances)),
        importances[indices],
        color=COLORS[:len(importances)],
        edgecolor='white',
    )
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([features[i] for i in indices], rotation=30, ha='right')
    ax.set_title('Feature Importance (Random Forest)', fontsize=14, pad=14)
    ax.set_ylabel('Importance Score', fontsize=11)
    for bar, val in zip(bars, importances[indices]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    ax.grid(axis='y', alpha=0.4)
    fig.tight_layout()
    return _fig_to_base64(fig)


# ─── Data visualisation charts ───────────────────────────────────────────────

def plot_technology_pie(df):
    """Pie chart of job records by technology domain."""
    counts = df['technology_domain'].value_counts()
    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index, autopct='%1.1f%%',
        colors=COLORS[:len(counts)], startangle=140,
        pctdistance=0.82, wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
    )
    for at in autotexts:
        at.set_fontsize(9)
    ax.set_title('Distribution by Technology Domain', fontsize=14, pad=16)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_salary_bar(df):
    """Average salary by technology domain."""
    avg_salary = df.groupby('technology_domain')['average_salary_usd'].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(avg_salary.index, avg_salary.values / 1000,
                  color=COLORS[:len(avg_salary)], edgecolor='white')
    for bar, val in zip(bars, avg_salary.values / 1000):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f'${val:.1f}K', ha='center', va='bottom', fontsize=8.5)
    ax.set_xlabel('Technology Domain', fontsize=12)
    ax.set_ylabel('Average Salary (USD Thousands)', fontsize=12)
    ax.set_title('Average Salary by Technology Domain', fontsize=14, pad=14)
    plt.xticks(rotation=20, ha='right')
    ax.grid(axis='y', alpha=0.4)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_patent_trend_line(df):
    """Patent frequency trend over years."""
    yearly = df.groupby('patent_year')['yearly_patent_frequency'].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(yearly['patent_year'], yearly['yearly_patent_frequency'],
            marker='o', linewidth=2.5, color=COLORS[0], markersize=7, label='Avg Patent Frequency')
    ax.fill_between(yearly['patent_year'], yearly['yearly_patent_frequency'],
                    alpha=0.15, color=COLORS[0])
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Average Patent Frequency', fontsize=12)
    ax.set_title('Patent Activity Trend Over Years', fontsize=14, pad=14)
    ax.grid(alpha=0.4)
    ax.legend()
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_demand_by_country(df):
    """Average job demand score by country."""
    country_demand = df.groupby('country_region')['estimated_job_demand_score'].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(country_demand.index, country_demand.values,
                   color=COLORS[:len(country_demand)], edgecolor='white')
    for bar, val in zip(bars, country_demand.values):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=9)
    ax.set_xlabel('Average Job Demand Score', fontsize=12)
    ax.set_title('Job Demand Score by Country', fontsize=14, pad=14)
    ax.grid(axis='x', alpha=0.4)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_growth_by_education(df):
    """Employment growth rate by education level."""
    edu_growth = df.groupby('required_education')['employment_growth_rate'].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(edu_growth.index, edu_growth.values * 100,
                  color=COLORS[:len(edu_growth)], edgecolor='white')
    for bar, val in zip(bars, edu_growth.values * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9.5)
    ax.set_xlabel('Required Education', fontsize=12)
    ax.set_ylabel('Average Employment Growth Rate (%)', fontsize=12)
    ax.set_title('Employment Growth Rate by Education Level', fontsize=14, pad=14)
    ax.grid(axis='y', alpha=0.4)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_demand_histogram(df):
    """Distribution of job demand scores."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df['estimated_job_demand_score'], bins=40,
            color=COLORS[0], edgecolor='white', alpha=0.85)
    ax.axvline(df['estimated_job_demand_score'].median(), color='red',
               linestyle='--', linewidth=1.8, label=f'Median = {df["estimated_job_demand_score"].median():.3f}')
    ax.set_xlabel('Estimated Job Demand Score', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Distribution of Job Demand Scores', fontsize=14, pad=14)
    ax.legend()
    ax.grid(alpha=0.4)
    fig.tight_layout()
    return _fig_to_base64(fig)


# ─── Prediction helper ───────────────────────────────────────────────────────

def predict_demand(input_data: dict):
    """Load saved model and predict demand for new inputs."""
    model_dir = settings.ML_MODELS_DIR
    model_path = os.path.join(model_dir, 'best_model.pkl')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')
    features_path = os.path.join(model_dir, 'features.pkl')
    model_name_path = os.path.join(model_dir, 'model_name.pkl')

    if not os.path.exists(model_path):
        return None, "Model not trained yet. Please train models first."

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    features = joblib.load(features_path)
    model_name = joblib.load(model_name_path) if os.path.exists(model_name_path) else 'Random Forest'

    # Build feature vector  (same order as training features)
    df_ref = pd.read_csv(settings.DATASET_PATH)
    le_edu = LabelEncoder().fit(df_ref['required_education'])
    le_country = LabelEncoder().fit(df_ref['country_region'])
    le_tech = LabelEncoder().fit(df_ref['technology_domain'])
    le_relevance = LabelEncoder().fit(df_ref['job_relevance_type'])

    try:
        row = pd.DataFrame([[
            float(input_data.get('embedding_similarity', 0.5)),
            int(input_data.get('yearly_patent_frequency', 50)),
            float(input_data.get('employment_growth_rate', 0.05)),
            int(input_data.get('average_salary_usd', 80000)),
            int(input_data.get('patent_year', 2022)),
            int(le_edu.transform([input_data.get('required_education', 'Bachelor')])[0]),
            int(le_country.transform([input_data.get('country_region', 'USA')])[0]),
            int(le_tech.transform([input_data.get('technology_domain', 'AI')])[0]),
            int(le_relevance.transform([input_data.get('job_relevance_type', 'Core')])[0]),
        ]], columns=features)
        model_input = scaler.transform(row) if scaler is not None else row
        prediction = model.predict(model_input)[0]
        label = 'High Demand' if prediction == 1 else 'Low Demand'
        confidence = _prediction_confidence(model, model_input, prediction)
        return {
            'label': label,
            'confidence': confidence,
            'prediction': int(prediction),
            'model_name': model_name,
        }, None
    except Exception as e:
        return None, str(e)
