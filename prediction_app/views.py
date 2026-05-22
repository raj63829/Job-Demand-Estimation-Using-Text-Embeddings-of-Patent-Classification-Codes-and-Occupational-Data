from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse
import pandas as pd
from django.conf import settings
from . import ml_model

_cached_results = {}   # simple in-process cache
TRAINING_MODELS = [
    'Logistic Regression',
    'Decision Tree',
    'Random Forest',
    'KNN',
    'Gradient Boosting',
    'SVM',
]
TRAINING_FEATURES = [
    'embedding_similarity',
    'yearly_patent_frequency',
    'employment_growth_rate',
    'average_salary_usd',
    'patent_year',
    'required_education',
    'country_region',
    'technology_domain',
    'job_relevance_type',
]


def _get_df():
    return pd.read_csv(settings.DATASET_PATH)


@login_required
def train_models(request):
    """Train all models and show results."""
    global _cached_results
    if request.method == 'POST':
        try:
            results, X_test, y_test, features, df = ml_model.train_all_models(print)

            # Build per-model charts
            charts = {}
            for name, res in results.items():
                charts[name] = ml_model.plot_confusion_matrix(res['confusion_matrix'], name)

            comparison_bar = ml_model.plot_model_comparison_bar(results)
            comparison_line = ml_model.plot_model_comparison_line(results)
            feature_imp = ml_model.plot_feature_importance(results)

            # Store summary (no heavy objects)
            _cached_results = {
                name: {k: v for k, v in res.items() if k not in ('model', 'y_test', 'y_pred', 'class_report')}
                for name, res in results.items()
            }

            model_table = [
                {
                    'name': name,
                    'accuracy': res['accuracy'],
                    'precision': res['precision'],
                    'recall': res['recall'],
                    'f1': res['f1'],
                    'training_seconds': res.get('training_seconds'),
                }
                for name, res in results.items()
            ]

            context = {
                'model_table': model_table,
                'confusion_charts': charts,
                'comparison_bar': comparison_bar,
                'comparison_line': comparison_line,
                'feature_imp': feature_imp,
                'best_model': max(results, key=lambda m: results[m]['accuracy']),
                'trained': True,
            }
            return render(request, 'prediction_app/train_results.html', context)

        except Exception as e:
            messages.error(request, f'Training error: {str(e)}')
            return redirect('prediction_app:train')

    return render(request, 'prediction_app/train.html', {
        'training_models': TRAINING_MODELS,
        'training_features': TRAINING_FEATURES,
    })


@login_required
def predict(request):
    """Single-record prediction interface."""
    df = _get_df()
    tech_domains = sorted(df['technology_domain'].unique())
    countries = sorted(df['country_region'].unique())
    educations = sorted(df['required_education'].unique())
    relevance_types = sorted(df['job_relevance_type'].unique())

    result = None
    error = None

    if request.method == 'POST':
        input_data = {
            'embedding_similarity': request.POST.get('embedding_similarity', 0.5),
            'yearly_patent_frequency': request.POST.get('yearly_patent_frequency', 50),
            'employment_growth_rate': request.POST.get('employment_growth_rate', 0.05),
            'average_salary_usd': request.POST.get('average_salary_usd', 80000),
            'patent_year': request.POST.get('patent_year', 2022),
            'required_education': request.POST.get('required_education', 'Bachelor'),
            'country_region': request.POST.get('country_region', 'USA'),
            'technology_domain': request.POST.get('technology_domain', 'Artificial Intelligence'),
            'job_relevance_type': request.POST.get('job_relevance_type', 'Core'),
        }
        result, error = ml_model.predict_demand(input_data)

    context = {
        'tech_domains': tech_domains,
        'countries': countries,
        'educations': educations,
        'relevance_types': relevance_types,
        'result': result,
        'error': error,
        'post_data': request.POST if request.method == 'POST' else {},
    }
    return render(request, 'prediction_app/predict.html', context)
