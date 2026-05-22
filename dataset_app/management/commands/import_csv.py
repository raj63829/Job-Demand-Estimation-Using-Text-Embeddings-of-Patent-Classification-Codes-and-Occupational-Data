"""
Management command: python manage.py import_csv
Bulk-imports job_demand_estimation_dataset_60k.csv into the database.
"""

from django.conf import settings
from django.core.management.base import BaseCommand

from dataset_app.importer import import_job_demand_csv


class Command(BaseCommand):
    help = 'Import the job demand CSV dataset into the database'

    def add_arguments(self, parser):
        parser.add_argument(
            '--path',
            type=str,
            default=str(settings.DATASET_PATH),
            help='Full path to the CSV file',
        )
        parser.add_argument(
            '--batch',
            type=int,
            default=5000,
            help='Batch size for bulk_create (default 5000)',
        )

    def handle(self, *args, **options):
        csv_path = options['path']
        batch_size = options['batch']

        self.stdout.write(f'Loading CSV from: {csv_path}')

        try:
            result = import_job_demand_csv(
                csv_path,
                batch_size=batch_size,
                progress_callback=lambda r: self.stdout.write(
                    f'  Processed {r.total_rows:,}; inserted {r.inserted:,}; skipped {r.skipped:,}',
                    ending='\r',
                ),
            )
        except FileNotFoundError:
            self.stderr.write(self.style.ERROR(f'File not found: {csv_path}'))
            return

        if result.inserted == 0:
            self.stdout.write(self.style.WARNING('All records already exist in DB.'))
            return

        self.stdout.write('')
        self.stdout.write(self.style.SUCCESS(
            f'Done! {result.inserted:,} new records inserted. {result.skipped:,} skipped.'
        ))
