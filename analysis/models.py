import uuid
from pathlib import Path

from django.db import models


class AnalysisStatus(models.TextChoices):
    PENDING = "pending", "Pending"
    PROCESSING = "processing", "Processing"
    COMPLETED = "completed", "Completed"
    FAILED = "failed", "Failed"


def _analysis_upload_path(instance: "Analysis", filename: str, kind: str) -> str:
    suffix = Path(filename).suffix.lower() or ".bin"
    return f"{kind}/{instance.id}/{kind}{suffix}"


def original_upload_to(instance: "Analysis", filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        ext = ".jpg"
    return f"uploads/{instance.id}/original{ext}"


def scalp_mask_upload_to(instance: "Analysis", filename: str) -> str:
    return f"masks/{instance.id}/scalp_mask.png"


def hair_mask_upload_to(instance: "Analysis", filename: str) -> str:
    return f"masks/{instance.id}/hair_mask.png"


def overlay_upload_to(instance: "Analysis", filename: str) -> str:
    return f"overlays/{instance.id}/overlay.jpg"


class Analysis(models.Model):
    """One uploaded photograph and its independent scalp/hair masks.

    Pixel coverage values are image-pixel measurements only.
    They are not severity, diagnosis, or medical assessment.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    image = models.ImageField(upload_to=original_upload_to)
    created_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(
        max_length=20,
        choices=AnalysisStatus.choices,
        default=AnalysisStatus.PENDING,
        db_index=True,
    )
    inference_time = models.FloatField(
        null=True,
        blank=True,
        help_text="Inference duration in seconds.",
    )
    original_width = models.PositiveIntegerField(null=True, blank=True)
    original_height = models.PositiveIntegerField(null=True, blank=True)
    scalp_pixel_count = models.PositiveIntegerField(null=True, blank=True)
    hair_pixel_count = models.PositiveIntegerField(null=True, blank=True)
    scalp_pixel_coverage = models.FloatField(
        null=True,
        blank=True,
        help_text="Percentage of image pixels predicted as visible scalp. Not a medical score.",
    )
    hair_pixel_coverage = models.FloatField(
        null=True,
        blank=True,
        help_text="Percentage of image pixels predicted as visible hair. Not a medical score.",
    )
    scalp_mask = models.FileField(upload_to=scalp_mask_upload_to, blank=True)
    hair_mask = models.FileField(upload_to=hair_mask_upload_to, blank=True)
    overlay = models.FileField(upload_to=overlay_upload_to, blank=True)
    error_message = models.TextField(blank=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name_plural = "analyses"

    def __str__(self) -> str:
        return f"Analysis {self.id} ({self.status})"
