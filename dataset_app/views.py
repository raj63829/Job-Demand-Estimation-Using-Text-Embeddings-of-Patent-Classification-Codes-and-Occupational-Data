from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Q
from django.contrib import messages
from django.http import JsonResponse
import os
from django.conf import settings
from .models import JobDemandData
from .importer import import_job_demand_csv


@login_required
def dataset_list(request):
    """List all dataset records with search and filter."""
    queryset = JobDemandData.objects.all()
    
    # Search
    search_query = request.GET.get('q', '').strip()
    if search_query:
        queryset = queryset.filter(
            Q(job_title__icontains=search_query) |
            Q(cpc_code__icontains=search_query) |
            Q(technology_domain__icontains=search_query) |
            Q(country_region__icontains=search_query)
        )
    
    # Filters
    tech_domain = request.GET.get('tech_domain', '').strip()
    country = request.GET.get('country', '').strip()
    education = request.GET.get('education', '').strip()
    year = request.GET.get('year', '').strip()

    if tech_domain:
        queryset = queryset.filter(technology_domain=tech_domain)
    if country:
        queryset = queryset.filter(country_region=country)
    if education:
        queryset = queryset.filter(required_education=education)
    if year:
        queryset = queryset.filter(patent_year=year)

    # Paginate
    paginator = Paginator(queryset, 20)
    page_number = request.GET.get('page', 1)
    page_obj = paginator.get_page(page_number)

    # Filter choices
    tech_domains = JobDemandData.objects.order_by().values_list('technology_domain', flat=True).distinct()
    countries = JobDemandData.objects.order_by().values_list('country_region', flat=True).distinct()
    educations = JobDemandData.objects.order_by().values_list('required_education', flat=True).distinct()
    years = JobDemandData.objects.order_by('patent_year').values_list('patent_year', flat=True).distinct()

    filter_params = request.GET.copy()
    filter_params.pop('page', None)

    context = {
        'page_obj': page_obj,
        'total_records': queryset.count(),
        'search_query': search_query,
        'tech_domains': sorted(tech_domains),
        'countries': sorted(countries),
        'educations': sorted(educations),
        'years': sorted(years),
        'selected_tech': tech_domain,
        'selected_country': country,
        'selected_education': education,
        'selected_year': year,
        'filter_query': filter_params.urlencode(),
    }
    return render(request, 'dataset_app/dataset_list.html', context)


@login_required
def dataset_detail(request, pk):
    record = get_object_or_404(JobDemandData, pk=pk)
    return render(request, 'dataset_app/dataset_detail.html', {'record': record})


@login_required
def import_csv(request):
    """Import CSV dataset into the database."""
    if request.method == 'POST':
        csv_path = settings.DATASET_PATH
        if not os.path.exists(csv_path):
            messages.error(request, f'Dataset file not found at: {csv_path}')
            return redirect('dataset_app:list')
        
        try:
            result = import_job_demand_csv(csv_path)
            messages.success(
                request,
                f'Successfully imported {result.inserted} records. {result.skipped} already existed.'
            )
        except Exception as e:
            messages.error(request, f'Error importing CSV: {str(e)}')
        
        return redirect('dataset_app:list')
    
    record_count = JobDemandData.objects.count()
    return render(request, 'dataset_app/import_csv.html', {'record_count': record_count})


@login_required
def delete_record(request, pk):
    if request.method == 'POST':
        record = get_object_or_404(JobDemandData, pk=pk)
        record.delete()
        messages.success(request, 'Record deleted successfully.')
    return redirect('dataset_app:list')


@login_required
def dataset_stats(request):
    """Return JSON stats for AJAX calls."""
    total = JobDemandData.objects.count()
    return JsonResponse({'total': total})
