from django.urls import path
from . import views

app_name = 'dataset_app'

urlpatterns = [
    path('', views.dataset_list, name='list'),
    path('<int:pk>/', views.dataset_detail, name='detail'),
    path('import/', views.import_csv, name='import'),
    path('delete/<int:pk>/', views.delete_record, name='delete'),
    path('stats/', views.dataset_stats, name='stats'),
]
