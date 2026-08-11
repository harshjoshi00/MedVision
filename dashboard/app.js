// ====================================================
// MedVision Dashboard — Main Application Logic
// ====================================================

const API_BASE = "http://localhost:8000";

// ---- State ----
const state = {
  serverOnline: false,
  modelInfo: null,
  health: null,
  predictionResult: null,
  selectedFile: null,
  currentPage: "overview",
};

// ---- Training results from last run ----
const TRAINING_RESULTS = {
  model: "MedViT-Base",
  params: "39.4M",
  epochs_run: 1,
  epochs_total: 1,
  batch_size: 4,
  optimizer: "AdamW",
  lr: 0.0001,
  scheduler: "cosine_warmup",
  loss_fn: "Focal Loss",
  dataset: "Dummy (200 samples)",
  metrics: {
    "Train Loss": 2.3066,
    "Val Loss": 2.3523,
    "Accuracy": 0.075,
    "Balanced Acc": 0.0873,
    "F1 Weighted": 0.0243,
    "F1 Macro": 0.0225,
    "Cohen Kappa": 0.0192,
    "AUROC Mean": 0.4718,
  },
};

// ---- Dataset registry ----
const DATASETS = [
  { name: "PathMNIST",       domain: "Pathology",    images: "107,180", task: "Multi-class (9)",  size: "~200MB",  method: "auto",   domainTag: "path" },
  { name: "Brain MRI",       domain: "Neuroimaging", images: "7,023",   task: "Multi-class (4)",  size: "~1.2GB",  method: "manual", domainTag: "brain" },
  { name: "NIH ChestX-ray14", domain: "Chest X-ray", images: "112,120", task: "Multi-label (14)", size: "~42GB",   method: "manual", domainTag: "xray" },
  { name: "CheXpert",         domain: "Chest X-ray", images: "224,316", task: "Multi-label (14)", size: "~11GB",   method: "manual", domainTag: "xray" },
  { name: "RSNA Pneumonia",   domain: "Chest X-ray", images: "30,000",  task: "Binary",          size: "~4GB",    method: "manual", domainTag: "xray" },
  { name: "Retinal OCT",      domain: "Retinal OCT", images: "84,495",  task: "Multi-class (4)", size: "~5.5GB",  method: "manual", domainTag: "retinal" },
  { name: "ISIC Skin Lesion", domain: "Dermatology",  images: "70,000+", task: "Multi-class (8)", size: "~9GB",    method: "manual", domainTag: "derm" },
  { name: "VinDr-CXR",        domain: "Chest X-ray", images: "18,000",  task: "Multi-label (22)", size: "~3GB",   method: "manual", domainTag: "xray" },
];

// ---- API Endpoints ----
const ENDPOINTS = [
  { method: "GET",  path: "/health",        desc: "Server health check and status" },
  { method: "GET",  path: "/model/info",    desc: "Model metadata, parameters, and class names" },
  { method: "POST", path: "/predict",       desc: "Classify a single medical image (upload file)" },
  { method: "POST", path: "/predict/batch", desc: "Batch classify multiple images" },
  { method: "GET",  path: "/docs",          desc: "Interactive Swagger UI documentation" },
];

// ==================================================
// Navigation
// ==================================================

function initNav() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const page = btn.dataset.page;
      navigateTo(page);
    });
  });
}

function navigateTo(page) {
  state.currentPage = page;
  // Update buttons
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
  const activeBtn = document.querySelector(`.nav-btn[data-page="${page}"]`);
  if (activeBtn) activeBtn.classList.add("active");
  // Update sections
  document.querySelectorAll(".page-section").forEach((s) => s.classList.remove("active"));
  const section = document.getElementById(`page-${page}`);
  if (section) section.classList.add("active");
}

// ==================================================
// API Calls
// ==================================================

async function fetchHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    state.health = await res.json();
    state.serverOnline = state.health.status === "healthy";
  } catch {
    state.serverOnline = false;
    state.health = null;
  }
  updateStatusIndicator();
}

async function fetchModelInfo() {
  try {
    const res = await fetch(`${API_BASE}/model/info`);
    state.modelInfo = await res.json();
  } catch {
    state.modelInfo = null;
  }
}

async function predictImage(file) {
  const formData = new FormData();
  formData.append("file", file);
  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      body: formData,
    });
    state.predictionResult = await res.json();
    return state.predictionResult;
  } catch (err) {
    console.error("Prediction failed:", err);
    return null;
  }
}

// ==================================================
// Rendering
// ==================================================

function updateStatusIndicator() {
  const dot = document.getElementById("status-dot");
  const label = document.getElementById("status-label");
  if (state.serverOnline) {
    dot.className = "status-dot";
    label.textContent = "API Online";
  } else {
    dot.className = "status-dot offline";
    label.textContent = "API Offline";
  }
}

function renderOverview() {
  const params = state.modelInfo ? formatNumber(state.modelInfo.num_parameters) : "39.4M";
  const classes = state.modelInfo ? state.modelInfo.num_classes : 14;
  const device = state.health ? state.health.device.toUpperCase() : "CPU";

  document.getElementById("ov-params").textContent = params;
  document.getElementById("ov-classes").textContent = classes;
  document.getElementById("ov-device").textContent = device;
  document.getElementById("ov-datasets").textContent = "7";
  document.getElementById("ov-images").textContent = "700K+";
  document.getElementById("ov-tests").textContent = "26/26";
}

function renderDatasets() {
  const tbody = document.getElementById("datasets-tbody");
  tbody.innerHTML = "";
  DATASETS.forEach((ds) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td style="font-weight:600;color:var(--text-primary)">${ds.name}</td>
      <td><span class="tag ${ds.domainTag}">${ds.domain}</span></td>
      <td>${ds.images}</td>
      <td>${ds.task}</td>
      <td>${ds.size}</td>
      <td><span class="tag ${ds.method}">${ds.method === 'auto' ? 'Auto' : 'Manual'}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderTraining() {
  const m = TRAINING_RESULTS.metrics;
  // Metric cards
  const metricsHtml = Object.entries(m).map(([k, v]) => {
    let cls = "";
    if (k.includes("AUROC") || k.includes("Acc") || k.includes("F1")) {
      cls = v > 0.5 ? "good" : v > 0.3 ? "warn" : "bad";
    }
    const display = typeof v === "number" ? (v < 1 ? (v * 100).toFixed(2) + "%" : v.toFixed(4)) : v;
    return `<div class="metric-item">
      <div class="metric-item__label">${k}</div>
      <div class="metric-item__value ${cls}">${k.includes("Loss") ? v.toFixed(4) : display}</div>
    </div>`;
  }).join("");
  document.getElementById("training-metrics").innerHTML = metricsHtml;

  // Config items
  const configItems = [
    ["Model", TRAINING_RESULTS.model],
    ["Parameters", TRAINING_RESULTS.params],
    ["Optimizer", TRAINING_RESULTS.optimizer],
    ["Learning Rate", TRAINING_RESULTS.lr],
    ["Scheduler", TRAINING_RESULTS.scheduler],
    ["Loss Function", TRAINING_RESULTS.loss_fn],
    ["Batch Size", TRAINING_RESULTS.batch_size],
    ["Dataset", TRAINING_RESULTS.dataset],
    ["Epochs", `${TRAINING_RESULTS.epochs_run}/${TRAINING_RESULTS.epochs_total}`],
  ];
  document.getElementById("training-config").innerHTML = configItems.map(([k, v]) =>
    `<div class="config-item"><span class="config-item__key">${k}</span><span class="config-item__val">${v}</span></div>`
  ).join("");

  // Bar chart for metrics
  renderMetricsBarChart(m);
}

function renderMetricsBarChart(metrics) {
  const container = document.getElementById("metrics-bar-chart");
  const filteredEntries = Object.entries(metrics).filter(([k]) => !k.includes("Loss"));
  const maxVal = 1; // all are 0..1

  container.innerHTML = filteredEntries.map(([k, v]) => {
    const pct = Math.max(2, (v / maxVal) * 100);
    const shortName = k.replace("Val ", "").replace("Mean", "").trim();
    return `<div class="bar-item">
      <div class="bar-fill" style="height:${pct}%" data-value="${(v * 100).toFixed(1)}%"></div>
      <div class="bar-label">${shortName}</div>
    </div>`;
  }).join("");
}

function renderDatasetDonut() {
  const svg = document.getElementById("dataset-donut");
  const legend = document.getElementById("dataset-legend");
  const data = [
    { label: "Chest X-ray", value: 384436, color: "#4f5de4" },
    { label: "Pathology", value: 107180, color: "#22c997" },
    { label: "Retinal OCT", value: 84495, color: "#e84f6a" },
    { label: "Dermatology", value: 70000, color: "#f5a623" },
  ];
  const total = data.reduce((s, d) => s + d.value, 0);
  const radius = 56;
  const circumference = 2 * Math.PI * radius;
  let offset = 0;

  svg.innerHTML = "";
  data.forEach((d) => {
    const pct = d.value / total;
    const dashLen = pct * circumference;
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", "80");
    circle.setAttribute("cy", "80");
    circle.setAttribute("r", String(radius));
    circle.setAttribute("class", "donut-segment");
    circle.setAttribute("stroke", d.color);
    circle.setAttribute("stroke-dasharray", `${dashLen} ${circumference - dashLen}`);
    circle.setAttribute("stroke-dashoffset", String(-offset));
    svg.appendChild(circle);
    offset += dashLen;
  });

  legend.innerHTML = data.map((d) => `
    <div class="donut-legend-item">
      <div class="donut-legend-dot" style="background:${d.color}"></div>
      ${d.label} (${((d.value / total) * 100).toFixed(1)}%)
    </div>
  `).join("");
}

function renderEndpoints() {
  const container = document.getElementById("api-endpoints");
  container.innerHTML = ENDPOINTS.map((ep) => `
    <div class="endpoint-card">
      <div class="endpoint-card__header">
        <span class="endpoint-card__method ${ep.method.toLowerCase()}">${ep.method}</span>
        <span class="endpoint-card__path">${ep.path}</span>
      </div>
      <div class="endpoint-card__desc">${ep.desc}</div>
    </div>
  `).join("");
}

// ==================================================
// Prediction UI
// ==================================================

function initPrediction() {
  const uploadArea = document.getElementById("upload-area");
  const fileInput = document.getElementById("file-input");
  const predictBtn = document.getElementById("predict-btn");

  // Drag & drop
  uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadArea.classList.add("dragover");
  });
  uploadArea.addEventListener("dragleave", () => uploadArea.classList.remove("dragover"));
  uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleFileSelect(e.dataTransfer.files[0]);
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length) handleFileSelect(e.target.files[0]);
  });

  predictBtn.addEventListener("click", runPrediction);
}

function handleFileSelect(file) {
  state.selectedFile = file;
  const preview = document.getElementById("image-preview");
  const previewContainer = document.getElementById("preview-container");
  const uploadDefault = document.getElementById("upload-default");
  const predictBtn = document.getElementById("predict-btn");

  const reader = new FileReader();
  reader.onload = (e) => {
    preview.src = e.target.result;
    previewContainer.style.display = "block";
    uploadDefault.style.display = "none";
    predictBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

async function runPrediction() {
  if (!state.selectedFile) return;
  const predictBtn = document.getElementById("predict-btn");
  const resultsPanel = document.getElementById("results-panel");

  predictBtn.disabled = true;
  predictBtn.innerHTML = '<div class="spinner" style="width:16px;height:16px;border-width:2px"></div> Analyzing...';
  resultsPanel.innerHTML = '<div class="loading-text"><div class="spinner"></div><p style="margin-top:12px">Running inference through MedViT...</p></div>';

  const result = await predictImage(state.selectedFile);

  predictBtn.disabled = false;
  predictBtn.innerHTML = '&#9889; Run Prediction';

  if (!result) {
    resultsPanel.innerHTML = '<div class="empty-state"><div class="empty-state__icon">&#9888;</div><div class="empty-state__text">Prediction failed. Is the API server running?</div></div>';
    return;
  }

  renderPredictionResults(result);
}

function renderPredictionResults(result) {
  const panel = document.getElementById("results-panel");
  const probs = result.class_probabilities;
  const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  const top = sorted.slice(0, 8); // show top 8

  let html = `
    <div class="card__header">
      <span class="card__title">Classification Results</span>
      <span class="card__badge green">Predicted: ${result.predicted_class}</span>
    </div>
    <div style="margin-bottom:8px;font-size:13px;color:var(--text-secondary)">
      Confidence: <strong style="color:var(--accent)">${(result.confidence * 100).toFixed(1)}%</strong>
    </div>
  `;

  top.forEach(([name, prob]) => {
    const pct = (prob * 100).toFixed(1);
    html += `
      <div class="result-bar">
        <span class="result-bar__name">${name}</span>
        <div class="result-bar__track">
          <div class="result-bar__fill" style="width:${pct}%"></div>
        </div>
        <span class="result-bar__pct">${pct}%</span>
      </div>
    `;
  });

  html += `<div class="inference-badge">&#9201; ${result.inference_time_ms.toFixed(1)}ms inference time</div>`;
  panel.innerHTML = html;
}

// ==================================================
// Helpers
// ==================================================

function formatNumber(n) {
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
  return String(n);
}

// Navbar scroll shadow
function initScrollShadow() {
  const navbar = document.querySelector(".navbar");
  window.addEventListener("scroll", () => {
    navbar.classList.toggle("scrolled", window.scrollY > 4);
  });
}

// ==================================================
// Init
// ==================================================

async function init() {
  initNav();
  initPrediction();
  initScrollShadow();
  navigateTo("overview");

  // Fetch live data
  await Promise.all([fetchHealth(), fetchModelInfo()]);
  renderOverview();
  renderDatasets();
  renderTraining();
  renderDatasetDonut();
  renderEndpoints();

  // Refresh health every 15s
  setInterval(fetchHealth, 15000);
}

document.addEventListener("DOMContentLoaded", init);
