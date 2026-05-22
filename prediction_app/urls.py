from django.urls import path
from . import views

app_name = 'prediction_app'

urlpatterns = [
    path('train/', views.train_models, name='train'),
    path('predict/', views.predict, name='predict'),
]
