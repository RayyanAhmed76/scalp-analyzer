from django.contrib import admin

from analysis.models import Analysis


@admin.register(Analysis)
class AnalysisAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "status",
        "created_at",
        "scalp_pixel_coverage",
        "hair_pixel_coverage",
        "inference_time",
    )
    list_filter = ("status",)
    readonly_fields = (
        "id",
        "created_at",
        "status",
        "inference_time",
        "original_width",
        "original_height",
        "scalp_pixel_count",
        "hair_pixel_count",
        "scalp_pixel_coverage",
        "hair_pixel_coverage",
        "error_message",
    )
    search_fields = ("id",)
