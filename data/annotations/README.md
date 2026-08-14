# New scalp + hair annotations

This folder holds **new** 3-class masks. Do not copy old condition labels here.

## Target classes

| ID | Name | Meaning |
|----|------|---------|
| 0 | background | everything that is not visible scalp or visible hair |
| 1 | scalp | visible / exposed scalp skin only |
| 2 | hair | all visible hair fibers, combined into one class |

## Layout for verified masks

```
data/annotations/verified/
  images/
    example_001.jpg
  masks/
    example_001.png
```

The mask PNG must be a single-channel image whose pixel values are only `0`, `1`, and `2`.
Mask size must match the image size exactly.

## Rules

- Annotate only scalp that is actually visible.
- Do not guess scalp hidden behind hair.
- Where a hair strand crosses skin: hair pixels = 2, skin pixels = 1.
- Do not label dandruff, flakes, oil, redness, or shadows as scalp or hair.
- Quality over quantity.
- Phase 1: verify only the 37 `scalp-Forked` images in the Django annotator.
- An annotation is finished only when it is marked **VERIFIED**.
- Drafts may exist in `data/annotations/drafts/` and are not training data.

See `docs/ANNOTATION_GUIDE.md`.
