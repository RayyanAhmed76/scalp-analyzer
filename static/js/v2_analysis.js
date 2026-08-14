(() => {
  const DEFAULT_OPACITY = 0.5;
  const ANALYZE_API = window.SCALP_ANALYSIS_API || "/api/region/v4/analyze/";
  const state = {
    file: null,
    capturedBlob: null,
    stream: null,
    result: null,
    busy: false,
  };

  function csrfToken() {
    const cookie = document.cookie.match(/(?:^|; )csrftoken=([^;]+)/);
    if (cookie) return decodeURIComponent(cookie[1]);
    const node = document.querySelector("[name=csrfmiddlewaretoken]");
    return node ? node.value : "";
  }

  function $(id) {
    return document.getElementById(id);
  }

  function setError(text) {
    const line = $("error-line");
    if (!line) return;
    line.hidden = !text;
    line.textContent = text || "";
  }

  function setStatus(text) {
    const line = $("status-line");
    if (line) line.textContent = text || "";
  }

  function setBusy(on, message) {
    state.busy = on;
    const analyze = $("btn-analyze");
    const loading = $("loading-state");
    if (analyze) analyze.disabled = on || !hasInput();
    if (loading) {
      loading.hidden = !on;
      loading.style.display = on ? "flex" : "none";
    }
    setStatus(on ? message || "Analyzing scalp..." : "");
  }

  function hasInput() {
    return Boolean(state.file || state.capturedBlob);
  }

  function showPreview(url) {
    const wrap = $("preview-wrap");
    const img = $("preview-image");
    if (!wrap || !img) return;
    img.src = url;
    wrap.hidden = false;
  }

  function stopStream() {
    if (!state.stream) return;
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
    const video = $("camera-video");
    if (video) video.srcObject = null;
  }

  function switchMode(mode) {
    const isCamera = mode === "camera";
    $("upload-panel").hidden = isCamera;
    $("camera-panel").hidden = !isCamera;
    $("mode-upload")?.classList.toggle("is-active", !isCamera);
    $("mode-camera")?.classList.toggle("is-active", isCamera);
    setError("");
    if (isCamera) {
      startCamera();
    } else {
      stopStream();
    }
  }

  async function startCamera() {
    const video = $("camera-video");
    const still = $("camera-still");
    const status = $("camera-status");
    const capture = $("btn-capture");
    const retake = $("btn-retake");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setError("Camera access was denied. You can still upload an image.");
      switchMode("upload");
      return;
    }
    status.textContent = "Starting camera…";
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      video.srcObject = state.stream;
      video.hidden = false;
      still.hidden = true;
      capture.hidden = false;
      retake.hidden = true;
      status.textContent = "Camera preview";
    } catch (error) {
      stopStream();
      setError("Camera access was denied. You can still upload an image.");
      switchMode("upload");
    }
  }

  function captureFrame() {
    const video = $("camera-video");
    const canvas = $("camera-canvas");
    const still = $("camera-still");
    const width = video.videoWidth || 1280;
    const height = video.videoHeight || 720;
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d").drawImage(video, 0, 0, width, height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      state.capturedBlob = blob;
      state.file = null;
      const url = URL.createObjectURL(blob);
      still.src = url;
      still.hidden = false;
      video.hidden = true;
      $("btn-capture").hidden = true;
      $("btn-retake").hidden = false;
      $("camera-status").textContent = "Captured still image";
      showPreview(url);
      $("btn-analyze").disabled = false;
    }, "image/jpeg", 0.92);
    stopStream();
  }

  function retake() {
    state.capturedBlob = null;
    $("camera-still").hidden = true;
    $("preview-wrap").hidden = true;
    $("btn-analyze").disabled = true;
    startCamera();
  }

  function applyLayers() {
    const scalpOn = $("toggle-scalp").checked;
    const hairOn = $("toggle-hair").checked;
    const opacity = Number($("opacity-slider").value);
    const scalp = $("scalp-layer");
    const hair = $("hair-layer");
    scalp.style.display = scalpOn ? "block" : "none";
    hair.style.display = hairOn ? "block" : "none";
    scalp.style.opacity = String(opacity);
    hair.style.opacity = String(opacity);
    $("opacity-value").textContent = opacity.toFixed(2);
  }

  function setView(mode) {
    document.querySelectorAll(".view-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.view === mode);
    });
    if (mode === "original") {
      $("toggle-scalp").checked = false;
      $("toggle-hair").checked = false;
    } else if (mode === "scalp") {
      $("toggle-scalp").checked = true;
      $("toggle-hair").checked = false;
    } else if (mode === "hair") {
      $("toggle-scalp").checked = false;
      $("toggle-hair").checked = true;
    } else {
      $("toggle-scalp").checked = true;
      $("toggle-hair").checked = true;
    }
    applyLayers();
  }

  function resetLayers() {
    $("toggle-scalp").checked = true;
    $("toggle-hair").checked = true;
    $("opacity-slider").value = String(DEFAULT_OPACITY);
    document.querySelectorAll(".view-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.view === "combined");
    });
    applyLayers();
  }

  function clearLayers() {
    $("toggle-scalp").checked = false;
    $("toggle-hair").checked = false;
    applyLayers();
  }

  function showResult(payload) {
    state.result = payload;
    $("original").src = payload.image;
    $("scalp-layer").src = payload.scalp_mask;
    $("hair-layer").src = payload.hair_mask;
    $("scalp-pct").textContent = `${Number(payload.scalp_pixel_percentage).toFixed(2)}%`;
    $("hair-pct").textContent = `${Number(payload.hair_pixel_percentage).toFixed(2)}%`;
    $("dim-line").textContent = `${payload.original_width} × ${payload.original_height}`;
    $("time-line").textContent = `Inference ${Number(payload.inference_time).toFixed(3)}s`;
    $("result-section").hidden = false;
    resetLayers();
  }

  async function submitAnalysis() {
    if (state.busy) return;
    const blob = state.file || state.capturedBlob;
    if (!blob) {
      setError("Select or capture an image first.");
      return;
    }
    setError("");
    setBusy(true, "Analyzing scalp...");
    const body = new FormData();
    body.append("image", blob, state.file?.name || "capture.jpg");
    try {
      const response = await fetch(ANALYZE_API, {
        method: "POST",
        body,
        headers: { "X-CSRFToken": csrfToken() },
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || !payload.success) {
        throw new Error(payload.message || payload.error || "Analysis failed.");
      }
      showResult(payload);
      setStatus("");
    } catch (error) {
      setError(error.message || "Analysis failed.");
    } finally {
      setBusy(false);
    }
  }

  function anotherAnalysis() {
    state.file = null;
    state.capturedBlob = null;
    state.result = null;
    $("image-input").value = "";
    $("preview-wrap").hidden = true;
    $("result-section").hidden = true;
    $("btn-analyze").disabled = true;
    setError("");
    setStatus("");
    stopStream();
    switchMode("upload");
  }

  function bind() {
    $("mode-upload")?.addEventListener("click", () => switchMode("upload"));
    $("mode-camera")?.addEventListener("click", () => switchMode("camera"));
    $("image-input")?.addEventListener("change", () => {
      const file = $("image-input").files && $("image-input").files[0];
      if (!file) return;
      state.file = file;
      state.capturedBlob = null;
      showPreview(URL.createObjectURL(file));
      $("btn-analyze").disabled = false;
      setError("");
    });
    const dropzone = document.querySelector(".dropzone");
    ["dragenter", "dragover"].forEach((name) => {
      dropzone?.addEventListener(name, (event) => {
        event.preventDefault();
        dropzone.classList.add("is-hover");
      });
    });
    ["dragleave", "drop"].forEach((name) => {
      dropzone?.addEventListener(name, (event) => {
        event.preventDefault();
        dropzone.classList.remove("is-hover");
      });
    });
    dropzone?.addEventListener("drop", (event) => {
      const file = event.dataTransfer?.files?.[0];
      if (!file) return;
      state.file = file;
      state.capturedBlob = null;
      showPreview(URL.createObjectURL(file));
      $("btn-analyze").disabled = false;
    });
    $("btn-analyze")?.addEventListener("click", submitAnalysis);
    $("btn-capture")?.addEventListener("click", captureFrame);
    $("btn-retake")?.addEventListener("click", retake);
    $("toggle-scalp")?.addEventListener("change", applyLayers);
    $("toggle-hair")?.addEventListener("change", applyLayers);
    $("opacity-slider")?.addEventListener("input", applyLayers);
    $("btn-reset-layers")?.addEventListener("click", resetLayers);
    $("btn-clear-overlays")?.addEventListener("click", clearLayers);
    $("btn-another")?.addEventListener("click", anotherAnalysis);
    document.querySelectorAll(".view-btn").forEach((btn) => {
      btn.addEventListener("click", () => setView(btn.dataset.view));
    });
    window.addEventListener("pagehide", stopStream);
  }

  bind();
})();
