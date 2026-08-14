from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import path
from django.views.generic import RedirectView

from analysis import v2_views, v4_views

# Primary frontend always served from analysis_page; API chosen by ACTIVE_REGION_MODEL.
# Both V2 and V4 analyze endpoints remain registered for rollback / verification.
urlpatterns = [
    path("admin/", admin.site.urls),
    path("", RedirectView.as_view(pattern_name="analysis-upload-page", permanent=False)),
    path("analysis/", v4_views.analysis_page, name="analysis-upload-page"),
    path("api/region/v4/analyze/", v4_views.v4_analyze_api, name="region-v4-analyze"),
    # Intact V2 backup endpoint — not used by the primary frontend while ACTIVE_REGION_MODEL=v4.
    path("api/region/v2/analyze/", v2_views.v2_analyze_api, name="region-v2-analyze"),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATICFILES_DIRS[0])
