from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
import pandas as pd
from django.conf import settings
from dataset_app.models import JobDemandData
from prediction_app import ml_model


def _get_df():
    return pd.read_csv(settings.DATASET_PATH)


@login_required
def home(request):
    """Main dashboard with KPI cards and summary charts."""
    db_count = JobDemandData.objects.count()
    df = _get_df()

    kpis = {
        'total_records': len(df),
        'db_records': db_count,
        'avg_demand': round(df['estimated_job_demand_score'].mean(), 4),
        'avg_salary': f"${int(df['average_salary_usd'].mean()):,}",
        'avg_growth': f"{round(df['employment_growth_rate'].mean() * 100, 1)}%",
        'tech_domains': df['technology_domain'].nunique(),
        'countries': df['country_region'].nunique(),
        'patent_years': f"{int(df['patent_year'].min())} – {int(df['patent_year'].max())}",
    }

    # Pre-build charts
    charts = {
        'tech_pie': ml_model.plot_technology_pie(df),
        'salary_bar': ml_model.plot_salary_bar(df),
        'patent_line': ml_model.plot_patent_trend_line(df),
        'country_bar': ml_model.plot_demand_by_country(df),
        'edu_bar': ml_model.plot_growth_by_education(df),
        'demand_hist': ml_model.plot_demand_histogram(df),
    }

    # Top 10 demanded jobs
    top_jobs = (
        df.groupby('job_title')['estimated_job_demand_score']
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
        .rename(columns={'estimated_job_demand_score': 'avg_score'})
    )
    top_jobs['avg_score'] = top_jobs['avg_score'].round(4)

    context = {
        'kpis': kpis,
        'charts': charts,
        'top_jobs': top_jobs.to_dict('records'),
    }
    return render(request, 'dashboard/home.html', context)


@login_required
def analytics(request):
    """Detailed analytics page."""
    df = _get_df()

    # Technology domain stats table
    tech_stats = (
        df.groupby('technology_domain')
        .agg(
            records=('record_id', 'count'),
            avg_demand=('estimated_job_demand_score', 'mean'),
            avg_salary=('average_salary_usd', 'mean'),
            avg_growth=('employment_growth_rate', 'mean'),
        )
        .round(4)
        .reset_index()
        .sort_values('avg_demand', ascending=False)
    )

    # Salary range chart per tech
    salary_range = (
        df.groupby('technology_domain')['average_salary_usd']
        .agg(['min', 'max', 'mean'])
        .reset_index()
    )

    # Year-over-year demand
    yoy = (
        df.groupby('patent_year')
        .agg(avg_demand=('estimated_job_demand_score', 'mean'),
             avg_growth=('employment_growth_rate', 'mean'))
        .round(4)
        .reset_index()
    )

    context = {
        'tech_stats': tech_stats.to_dict('records'),
        'salary_range': salary_range.to_dict('records'),
        'yoy': yoy.to_dict('records'),
        'charts': {
            'tech_pie': ml_model.plot_technology_pie(df),
            'salary_bar': ml_model.plot_salary_bar(df),
            'patent_line': ml_model.plot_patent_trend_line(df),
            'country_bar': ml_model.plot_demand_by_country(df),
            'edu_bar': ml_model.plot_growth_by_education(df),
        },
    }
    return render(request, 'dashboard/analytics.html', context)
