from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import path
from django.views.generic import RedirectView

from analysis import v2_views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", RedirectView.as_view(pattern_name="analysis-upload-page", permanent=False)),
    path("analysis/", v2_views.v2_analysis_page, name="analysis-upload-page"),
    path("api/region/v2/analyze/", v2_views.v2_analyze_api, name="region-v2-analyze"),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATICFILES_DIRS[0])
