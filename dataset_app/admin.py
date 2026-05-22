from django.contrib import admin
from .models import JobDemandData


@admin.register(JobDemandData)
class JobDemandAdmin(admin.ModelAdmin):
    list_display = ('record_id', 'job_title', 'technology_domain', 'country_region',
                    'patent_year', 'estimated_job_demand_score', 'average_salary_usd')
    list_filter = ('technology_domain', 'country_region', 'required_education',
                   'job_relevance_type', 'patent_year')
    search_fields = ('job_title', 'patent_id', 'cpc_code', 'task_description')
    ordering = ('record_id',)
