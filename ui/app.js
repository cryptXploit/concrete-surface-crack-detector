const state = {
  imageBase64: null,
  imageName: "sample.png",
  gtBase64: null,
  samplePath: "",
  overlayMode: "annotated",
  lastResult: null,
  debounceTimer: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), 3200);
}

function setStatus(busy, text) {
  const pill = $("status-pill");
  pill.textContent = text;
  pill.className = "pill " + (busy ? "pill-busy" : "pill-ready");
}

function readFileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function getParams() {
  return {
    method: $("method").value,
    enhancement: $("enhancement").value,
    clahe_clip: parseFloat($("clahe-clip").value),
    gamma: parseFloat($("gamma").value),
    blur_type: $("blur-type").value,
    blur_kernel: parseInt($("blur-kernel").value, 10),
    block_size: parseInt($("block-size").value, 10),
    constant: parseInt($("constant").value, 10),
    morph_kernel: parseInt($("morph-kernel").value, 10),
    min_area: parseInt($("min-area").value, 10),
    canny_low: parseInt($("canny-low").value, 10),
    canny_high: parseInt($("canny-high").value, 10),
  };
}

function syncBadges() {
  $("clahe-clip-val").textContent = $("clahe-clip").value;
  $("gamma-val").textContent = $("gamma").value;
  $("blur-kernel-val").textContent = $("blur-kernel").value;
  $("block-size-val").textContent = $("block-size").value;
  $("constant-val").textContent = $("constant").value;
  $("morph-kernel-val").textContent = $("morph-kernel").value;
  $("min-area-val").textContent = $("min-area").value;
  $("canny-val").textContent = `${$("canny-low").value} / ${$("canny-high").value}`;

  const enh = $("enhancement").value;
  $("clahe-group").classList.toggle("hidden", enh !== "clahe");
  $("gamma-group").classList.toggle("hidden", enh !== "gamma");
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const sel = $("sample-select");
    sel.innerHTML = '<option value="">-- Select sample image --</option>';
    data.samples.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.path;
      opt.textContent = s.label + (s.has_gt ? " (with GT)" : "");
      sel.appendChild(opt);
    });
    if (data.samples.length > 0) {
      sel.value = data.samples[0].path;
      state.samplePath = data.samples[0].path;
      state.imageName = data.samples[0].name;
      await runDetection();
    }
  } catch (err) {
    console.error(err);
  }
}

async function runDetection() {
  if (!state.imageBase64 && !state.samplePath) {
    showToast("Please upload an image or select a dataset sample first.");
    return;
  }
  setStatus(true, "Processing...");
  try {
    const payload = {
      image_base64: state.imageBase64,
      sample_path: state.samplePath,
      image_name: state.imageName,
      gt_base64: state.gtBase64,
      config: getParams(),
    };
    const res = await fetch("/api/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const text = await res.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch {
      throw new Error(`Server returned non-JSON (${res.status}): ${text.slice(0, 140)}`);
    }
    if (!res.ok) throw new Error(data.error || "Processing failed");
    state.lastResult = data;
    renderResult(data);
    setStatus(false, "Ready");
  } catch (err) {
    setStatus(false, "Error");
    showToast(err.message);
  }
}

function scheduleAutoRun() {
  syncBadges();
  if (!$("auto-run").checked) return;
  clearTimeout(state.debounceTimer);
  state.debounceTimer = setTimeout(runDetection, 180);
}

function renderResult(data) {
  const { summary, images, comparison } = data;
  $("active-image-info").textContent = `Active: ${state.imageName} (${summary.width}×${summary.height})`;

  // KPI cards
  const sevEl = $("kpi-severity");
  sevEl.textContent = summary.severity;
  sevEl.className = "kpi-value severity-badge " + (
    summary.severity.includes("Severe") ? "sev-high" :
    summary.severity.includes("Moderate") ? "sev-mod" : "sev-low"
  );
  $("kpi-area").textContent = `${summary.crack_area_percent.toFixed(2)}%`;
  $("kpi-length").textContent = `${summary.estimated_length_px} px`;
  $("kpi-components").textContent = `${summary.components}`;
  $("kpi-time").textContent = `${summary.processing_time_ms.toFixed(2)} ms`;

  // Split view
  $("img-before").src = images.input;
  $("img-after").src = images[state.overlayMode] || images.annotated;

  // Stages grid
  const stageList = [
    ["1. Original Input", images.input],
    ["2. Grayscale", images.grayscale],
    ["3. Enhanced", images.enhanced],
    ["4. Noise Filtered", images.smoothed],
    ["5. Canny Edges", images.canny_edges],
    ["6. Black-Hat Response", images.blackhat_response],
    ["7. Otsu Mask", images.otsu_mask],
    ["8. Adaptive Mask", images.adaptive_mask],
    ["9. Final Crack Overlay", images.annotated],
  ];
  $("stages-grid").innerHTML = stageList
    .map(([title, src]) => `
      <div class="stage-card">
        <div class="stage-card-head">${title}</div>
        <img src="${src}" alt="${title}" />
      </div>
    `)
    .join("");

  // Comparison table
  const hasGt = summary.has_ground_truth;
  document.querySelectorAll(".gt-col").forEach((el) => el.classList.toggle("hidden", !hasGt));

  const tbody = $("comparison-table").querySelector("tbody");
  tbody.innerHTML = comparison
    .map((row) => `
      <tr class="${row.selected ? "selected-row" : ""}">
        <td><strong>${row.method.toUpperCase()}</strong> ${row.selected ? '<span class="val-badge">Selected</span>' : ""}</td>
        <td>${row.foreground_pixels}</td>
        <td>${row.foreground_percent.toFixed(3)}%</td>
        <td>${row.components}</td>
        <td>${row.estimated_length_px}</td>
        <td>${row.severity}</td>
        <td>${row.processing_time_ms.toFixed(2)}</td>
        <td class="gt-col ${hasGt ? "" : "hidden"}">${hasGt ? row.accuracy.toFixed(4) : ""}</td>
        <td class="gt-col ${hasGt ? "" : "hidden"}">${hasGt ? row.precision.toFixed(4) : ""}</td>
        <td class="gt-col ${hasGt ? "" : "hidden"}">${hasGt ? row.recall.toFixed(4) : ""}</td>
        <td class="gt-col ${hasGt ? "" : "hidden"}">${hasGt ? `<strong>${row.f1.toFixed(4)}</strong>` : ""}</td>
        <td class="gt-col ${hasGt ? "" : "hidden"}">${hasGt ? row.iou.toFixed(4) : ""}</td>
      </tr>
    `)
    .join("");

  // Mask comparison cards
  const masks = [
    ["Otsu Global", images.otsu_mask],
    ["Adaptive Gaussian", images.adaptive_mask],
    ["Black-Hat + Otsu", images.blackhat_mask],
    ["Hybrid (Adaptive ∩ Black-Hat)", images.hybrid_mask],
  ];
  $("mask-compare-grid").innerHTML = masks
    .map(([title, src]) => `
      <div class="stage-card">
        <div class="stage-card-head">${title}</div>
        <img src="${src}" alt="${title}" />
      </div>
    `)
    .join("");

  // Histogram & Edges
  $("img-histogram").src = images.histogram;
  $("img-canny").src = images.canny_edges;
  $("img-sobel").src = images.sobel_edges;
  $("contrast-stats").innerHTML = `
    <span>Raw RMS Contrast: <strong>${summary.rms_contrast_raw}</strong></span>
    <span>Enhanced RMS Contrast: <strong>${summary.rms_contrast_enhanced}</strong></span>
    <span>Canny Edge Density: <strong>${summary.canny_edge_density_percent}%</strong></span>
  `;
}

function initSplitSlider() {
  const container = $("split-container");
  const divider = $("split-divider");
  const afterWrap = $("split-after-wrap");
  let dragging = false;

  const updatePos = (clientX) => {
    const rect = container.getBoundingClientRect();
    let pct = ((clientX - rect.left) / rect.width) * 100;
    pct = Math.max(0, Math.min(100, pct));
    divider.style.left = `${pct}%`;
    afterWrap.style.clipPath = `inset(0 0 0 ${pct}%)`;
  };

  container.addEventListener("mousedown", (e) => {
    dragging = true;
    updatePos(e.clientX);
  });
  window.addEventListener("mousemove", (e) => {
    if (dragging) updatePos(e.clientX);
  });
  window.addEventListener("mouseup", () => { dragging = false; });

  container.addEventListener("touchstart", (e) => {
    dragging = true;
    updatePos(e.touches[0].clientX);
  }, { passive: true });
  window.addEventListener("touchmove", (e) => {
    if (dragging) updatePos(e.touches[0].clientX);
  }, { passive: true });
  window.addEventListener("touchend", () => { dragging = false; });
}

function initEvents() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  // Overlay mode pills
  document.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".mode-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.overlayMode = pill.dataset.overlay;
      if (state.lastResult) {
        $("img-after").src = state.lastResult.images[state.overlayMode];
      }
    });
  });

  // Dropzone & Upload button
  const dz = $("dropzone");
  const fileIn = $("file-input");
  dz.addEventListener("click", () => fileIn.click());
  $("btn-browse").addEventListener("click", () => fileIn.click());
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", async (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) {
      state.imageBase64 = await readFileAsBase64(file);
      state.imageName = file.name;
      state.samplePath = "";
      $("sample-select").value = "";
      runDetection();
    }
  });
  fileIn.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (file) {
      state.imageBase64 = await readFileAsBase64(file);
      state.imageName = file.name;
      state.samplePath = "";
      $("sample-select").value = "";
      fileIn.value = "";
      runDetection();
    }
  });

  // Ground truth upload
  $("gt-input").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (file) {
      state.gtBase64 = await readFileAsBase64(file);
      runDetection();
    }
  });
  $("btn-clear-gt").addEventListener("click", () => {
    $("gt-input").value = "";
    state.gtBase64 = null;
    runDetection();
  });

  // Sample select
  $("sample-select").addEventListener("change", (e) => {
    if (e.target.value) {
      state.samplePath = e.target.value;
      state.imageBase64 = null;
      state.gtBase64 = null;
      $("gt-input").value = "";
      state.imageName = e.target.options[e.target.selectedIndex].text.split(" ")[0];
      runDetection();
    }
  });

  // Controls
  const controlIds = [
    "method", "enhancement", "clahe-clip", "gamma", "blur-type",
    "blur-kernel", "block-size", "constant", "morph-kernel", "min-area",
    "canny-low", "canny-high"
  ];
  controlIds.forEach((id) => {
    $(id).addEventListener("input", scheduleAutoRun);
    $(id).addEventListener("change", scheduleAutoRun);
  });

  $("btn-run").addEventListener("click", runDetection);

  $("btn-reset").addEventListener("click", () => {
    $("method").value = "adaptive";
    $("enhancement").value = "clahe";
    $("clahe-clip").value = "2.5";
    $("gamma").value = "1.4";
    $("blur-type").value = "gaussian";
    $("blur-kernel").value = "3";
    $("block-size").value = "35";
    $("constant").value = "7";
    $("morph-kernel").value = "3";
    $("min-area").value = "15";
    $("canny-low").value = "50";
    $("canny-high").value = "150";
    syncBadges();
    runDetection();
  });

  // Export bundle
  $("btn-export").addEventListener("click", async () => {
    if (!state.imageBase64 && !state.samplePath) return;
    setStatus(true, "Exporting...");
    try {
      const res = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: state.imageBase64,
          sample_path: state.samplePath,
          image_name: state.imageName,
          gt_base64: state.gtBase64,
          config: getParams(),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Export failed");
      showToast(`Saved all stages & contact sheet to ${data.output_dir}`);
      setStatus(false, "Ready");
    } catch (err) {
      setStatus(false, "Error");
      showToast(err.message);
    }
  });

  // Benchmark runner
  $("btn-run-benchmark").addEventListener("click", async () => {
    setStatus(true, "Running Benchmark...");
    $("benchmark-output").innerHTML = "<p class='hint-text'>Evaluating all 24 images across 4 methods. Please wait...</p>";
    try {
      const res = await fetch("/api/benchmark", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ config: getParams() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Benchmark failed");

      const rowsHtml = data.summary_rows.map((r) => `
        <tr>
          <td><strong>${r.method.toUpperCase()}</strong></td>
          <td>${r.images_evaluated}</td>
          <td>${r.avg_foreground_percent}%</td>
          <td>${r.avg_time_ms} ms</td>
          <td>${r.mean_accuracy ?? "-"}</td>
          <td>${r.mean_precision ?? "-"}</td>
          <td>${r.mean_recall ?? "-"}</td>
          <td><strong>${r.mean_f1 ?? "-"}</strong></td>
          <td>${r.mean_iou ?? "-"}</td>
        </tr>
      `).join("");

      $("benchmark-output").innerHTML = `
        <p class="hint-text" style="margin-bottom:10px;">Saved CSVs &amp; charts to <code>${data.output_dir}</code></p>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Method</th><th>Images</th><th>Avg Area</th><th>Avg Time</th>
                <th>Accuracy</th><th>Precision</th><th>Recall</th><th>Mean F1</th><th>Mean IoU</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
        <div class="benchmark-charts">
          ${data.charts.map((c) => `<img class="responsive-img" src="${c}" alt="Benchmark Chart" />`).join("")}
        </div>
      `;
      setStatus(false, "Ready");
      showToast("24-image benchmark completed!");
    } catch (err) {
      setStatus(false, "Error");
      showToast(err.message);
    }
  });
}

syncBadges();
initSplitSlider();
initEvents();
loadSamples();
