from dataclasses import dataclass

import pandas as pd
from django.db import transaction

from .models import JobDemandData


@dataclass
class ImportResult:
    total_rows: int = 0
    inserted: int = 0
    skipped: int = 0


def _build_record(row):
    return JobDemandData(
        record_id=int(row.record_id),
        patent_id=str(row.patent_id),
        patent_year=int(row.patent_year),
        cpc_code=str(row.cpc_code),
        cpc_description=str(row.cpc_description),
        job_title=str(row.job_title),
        task_description=str(row.task_description),
        embedding_similarity=float(row.embedding_similarity),
        yearly_patent_frequency=int(row.yearly_patent_frequency),
        estimated_job_demand_score=float(row.estimated_job_demand_score),
        employment_growth_rate=float(row.employment_growth_rate),
        average_salary_usd=int(row.average_salary_usd),
        required_education=str(row.required_education),
        country_region=str(row.country_region),
        technology_domain=str(row.technology_domain),
        job_relevance_type=str(row.job_relevance_type),
        created_at=str(row.created_at),
    )


def import_job_demand_csv(csv_path, batch_size=5000, chunk_size=10000, progress_callback=None):
    """
    Import CSV records with batched inserts.

    Existing record_id values are loaded once, then new records are inserted in
    bulk. This avoids the per-row SELECT/INSERT cycle from get_or_create.
    """
    existing_ids = set(JobDemandData.objects.values_list('record_id', flat=True))
    seen_ids = set()
    result = ImportResult()

    for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
        result.total_rows += len(chunk)
        objects = []

        for row in chunk.itertuples(index=False):
            record_id = int(row.record_id)
            if record_id in existing_ids or record_id in seen_ids:
                result.skipped += 1
                continue

            seen_ids.add(record_id)
            objects.append(_build_record(row))

            if len(objects) >= batch_size:
                with transaction.atomic():
                    JobDemandData.objects.bulk_create(objects, batch_size=batch_size, ignore_conflicts=True)
                result.inserted += len(objects)
                objects = []
                if progress_callback:
                    progress_callback(result)

        if objects:
            with transaction.atomic():
                JobDemandData.objects.bulk_create(objects, batch_size=batch_size, ignore_conflicts=True)
            result.inserted += len(objects)
            if progress_callback:
                progress_callback(result)

    return result
