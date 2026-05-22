#!/usr/bin/env bash
# Quick setup script for the Job Demand Prediction Django project
set -e

echo "=== Installing dependencies ==="
pip install -r requirements.txt

echo "=== Running migrations ==="
python manage.py makemigrations
python manage.py migrate

echo "=== Creating superuser (admin / admin123) ==="
python manage.py shell -c "
from django.contrib.auth.models import User
if not User.objects.filter(username='admin').exists():
    User.objects.create_superuser('admin', 'admin@example.com', 'admin123')
    print('Superuser created: admin / admin123')
else:
    print('Superuser already exists')
"

echo "=== Importing CSV dataset ==="
python manage.py import_csv

echo ""
echo "=== Setup complete! ==="
echo "Run:  python manage.py runserver"
echo "Open: http://127.0.0.1:8000"
echo "Login: admin / admin123"
