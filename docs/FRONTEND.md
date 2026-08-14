# Frontend

Django templates + HTML + CSS + vanilla JavaScript. No React, Next.js, or Vue.

## Pages

### Upload (`/`)

- Title: Scalp + Hair Analysis
- Upload Image
- Use Camera (`navigator.mediaDevices.getUserMedia`)
- Preview
- Analyze
- Loading text: `Analyzing image...`

### Camera

1. Click **Use Camera**
2. Browser asks for permission
3. Live preview
4. User positions the scalp
5. **Capture** freezes one frame (no continuous video inference)
6. **Retake** or **Analyze**
7. Captured JPEG is POSTed to `/api/analyze/`

This is real-time camera **capture**, not real-time segmentation.

### Result (`/result/<uuid>/`)

- Original photograph with a canvas overlay
- Independent layer toggles: Scalp (green `#059669`), Hair (blue `#2563EB`)
- Opacity slider
- Reset
- Clear overlays
- Separate thumbnails: Original, Scalp mask, Hair mask, Combined overlay

The canvas composites `scalp_mask` and `hair_mask` at render time. Masks are never flattened into one permanent frontend layer.

## Responsive

Layouts collapse to a single column below 900px. Camera UI uses `playsinline` for mobile browsers.

## Assets

- `static/css/style.css`
- `static/js/camera.js`
- `static/js/analysis.js`
