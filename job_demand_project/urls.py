from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.shortcuts import redirect

urlpatterns = [
    path('admin/', admin.site.urls),
    path('accounts/', include('accounts.urls')),
    path('dataset/', include('dataset_app.urls')),
    path('prediction/', include('prediction_app.urls')),
    path('dashboard/', include('dashboard.urls')),
    path('', lambda request: redirect('dashboard:home'), name='root'),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
