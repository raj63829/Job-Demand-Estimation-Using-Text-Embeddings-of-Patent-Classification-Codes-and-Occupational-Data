from django.db import models


class JobDemandData(models.Model):
    record_id = models.IntegerField(unique=True)
    patent_id = models.CharField(max_length=100)
    patent_year = models.IntegerField()
    cpc_code = models.CharField(max_length=50)
    cpc_description = models.TextField()
    job_title = models.CharField(max_length=200)
    task_description = models.TextField()
    embedding_similarity = models.FloatField()
    yearly_patent_frequency = models.IntegerField()
    estimated_job_demand_score = models.FloatField()
    employment_growth_rate = models.FloatField()
    average_salary_usd = models.IntegerField()
    required_education = models.CharField(max_length=100)
    country_region = models.CharField(max_length=100)
    technology_domain = models.CharField(max_length=100)
    job_relevance_type = models.CharField(max_length=100)
    created_at = models.DateField()

    class Meta:
        ordering = ['record_id']
        verbose_name = 'Job Demand Record'
        verbose_name_plural = 'Job Demand Records'

    def __str__(self):
        return f"{self.job_title} ({self.patent_year})"
