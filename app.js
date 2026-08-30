// SenseiSnipe — fully client-side pose analysis with MediaPipe.
// No backend: the model runs entirely in the browser. The .task model file
// is self-hosted in ./models, the WASM runtime loads from a CDN.
//
// Flow: estimate the pose for the WHOLE clip up front (with a progress bar),
// cache landmarks per frame, then replay them as an overlay perfectly synced
// to the video (no detection lag). Metrics are computed from those frames and
// compared against target ranges to produce positive/negative feedback + tips.

import {
  PoseLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

const MODEL_URL = "models/pose_landmarker_full.task";
const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";

const SAMPLE_FPS = 15; // poses-per-second precomputed for the overlay

// BlazePose 33-landmark indices we care about.
const LM = {
  L_SH: 11, R_SH: 12,
  L_EL: 13, R_EL: 14,
  L_WR: 15, R_WR: 16,
  L_HIP: 23, R_HIP: 24,
  L_KN: 25, R_KN: 26,
  L_AN: 27, R_AN: 28,
};

// Metric definitions: target ranges are the "basis of comparison". A measured
// value inside [good] reads as positive feedback; outside surfaces a tip.
// `views` marks which camera views a metric is reliable from ("all" = any):
//   side  → sagittal-plane (fore/aft, up/down): weight transfer, knee, follow
//   front/back → transverse rotation and lateral width.
// Target zones are practical starting ranges (defaults = wrist shot), kept broad
// because single-camera pose has ~10-12° of joint-angle error (worst in the
// transverse plane). Per-shot overrides live in SHOT_TYPES.
const METRICS = [
  {
    key: "weight", label: "Weight transfer", unit: "%", views: ["side"],
    disp: [0, 100], good: [55, 70], soft: 30,
    desc: "How far your weight sits over your front foot at release.",
    tip: "Drive off your back leg and get onto your front foot through the shot.",
    drill: "Slow-motion reps: push off the back leg and finish with your weight fully on the front foot.",
  },
  {
    key: "knee", label: "Leg loading (knee bend)", unit: "°", views: ["side"],
    disp: [0, 90], good: [25, 40], soft: 22,
    desc: "How much you flex your knees to load your legs (0° = straight).",
    tip: "Bend your knees more to load your legs — power starts from the ground up.",
    drill: "Shoot from a lower athletic stance and hold a deeper knee bend through the whole shot.",
  },
  {
    key: "stance", label: "Stance width", unit: "× sh", views: ["all"],
    disp: [0.8, 2.2], good: [1.1, 1.4], soft: 0.6,
    desc: "How wide your base is, relative to shoulder width.",
    tip: "Set a stable base a little wider than your shoulders.",
    drill: "Set your feet just wider than shoulder-width before every rep and keep them there.",
  },
  {
    key: "rotation", label: "Hip–shoulder rotation", unit: "°", views: ["front", "back"],
    disp: [0, 90], good: [30, 50], soft: 28,
    desc: "How much your trunk rotates (more rotation = more puck speed).",
    tip: "Rotate your hips and shoulders away from the net, then fire through the puck.",
    drill: "Exaggerate the coil: turn your shoulders back on the load, then rotate hard through the puck.",
  },
  {
    key: "follow", label: "Follow-through", unit: "°", views: ["side"],
    disp: [90, 180], good: [120, 160], soft: 45,
    desc: "How fully your arms extend through the finish.",
    tip: "Extend through the puck and finish toward your target.",
    drill: "Freeze your follow-through for a second after each shot, arms extended toward the target.",
  },
  {
    key: "wristspeed", label: "Wrist snap speed", unit: "m/s", views: ["all"],
    disp: [0, 14], good: [4, 9], soft: 4,
    desc: "Approximate peak wrist speed at release — best read against your own trend.",
    tip: "Snap your wrists hard through the release — that final flick drives puck speed.",
    drill: "Quick wrist-roll snaps (stickhandling flicks) to build a faster release.",
  },
  {
    key: "sequence", label: "Kinetic sequence", views: ["all"], bool: true,
    desc: "Whether power builds hips → shoulders → hands, in that order.",
    tip: "Start with your hips, then shoulders, and let your hands fire last.",
    drill: "Rehearse the order slowly — hips, then shoulders, then hands — like cracking a whip.",
  },
];

const WEIGHTS = {
  weight: 1.5, sequence: 1.5, wristspeed: 1.2, knee: 1, rotation: 1, follow: 1, stance: 0.8,
};

// Per-shot-type target overrides (defaults above = wrist shot).
// Snap = wrist-shot lower body but quicker/higher hand speed and less follow-through.
// Slap = deepest load, widest stance, biggest rotation, longest finish.
const SHOT_TYPES = {
  wrist: {},
  snap: { rotation: [35, 55], follow: [110, 150], wristspeed: [6, 12] },
  slap: {
    weight: [60, 75], knee: [35, 50], stance: [1.3, 1.7],
    rotation: [50, 75], follow: [130, 170], wristspeed: [6, 13],
  },
};

const els = {
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  browseBtn: document.getElementById("browseBtn"),
  resetBtn: document.getElementById("resetBtn"),
  uploadEmpty: document.getElementById("uploadEmpty"),
  previewWrap: document.getElementById("previewWrap"),
  previewImg: document.getElementById("previewImg"),
  previewVideo: document.getElementById("previewVideo"),
  overlay: document.getElementById("overlay"),
  progress: document.getElementById("progress"),
  progressLabel: document.getElementById("progressLabel"),
  progressFill: document.getElementById("progressFill"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  angleSelect: document.getElementById("angleSelect"),
  shotSelect: document.getElementById("shotSelect"),
  copyBtn: document.getElementById("copyBtn"),
  saveCardBtn: document.getElementById("saveCardBtn"),
  history: document.getElementById("history"),
  sparkline: document.getElementById("sparkline"),
  historyList: document.getElementById("historyList"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
  resultsPlaceholder: document.getElementById("resultsPlaceholder"),
  analysisResult: document.getElementById("analysisResult"),
  scorecard: document.getElementById("scorecard"),
  scoreNum: document.getElementById("scoreNum"),
  scoreVerdict: document.getElementById("scoreVerdict"),
  feedbackList: document.getElementById("feedbackList"),
  jumpHint: document.getElementById("jumpHint"),
  qualityBanner: document.getElementById("qualityBanner"),
  drillCard: document.getElementById("drillCard"),
  trendInsight: document.getElementById("trendInsight"),
  apiStatus: document.getElementById("apiStatus"),
  year: document.getElementById("year"),
};

let landmarker = null;
let drawingUtils = null;
let currentFile = null;
let processing = false;
let selectedAngle = "side";
let selectedShot = "wrist";
let lastResult = null; // so toggling camera angle / shot type re-renders without recompute
let lastScore = 0;
let annotateKey = null; // metric whose angle arc to overlay on a jumped frame
let poseFrames = []; // [{ t, landmarks }] sorted by time, for synced replay

els.year.textContent = new Date().getFullYear();
const ctx = els.overlay.getContext("2d");
drawingUtils = new DrawingUtils(ctx);

/* ---------------- Model loading (lazy) ---------------- */
let modelPromise = null;

// Load the model on demand (first upload / analyze), not on page load — keeps
// initial load fast and avoids spinning up WebGL before it's needed.
function ensureModel() {
  if (!modelPromise) modelPromise = loadLandmarker();
  return modelPromise;
}

async function loadLandmarker() {
  setStatus("loading", "Loading model…");
  try {
    const vision = await FilesetResolver.forVisionTasks(WASM_URL);
    landmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
      runningMode: "IMAGE",
      numPoses: 1,
    });
    setStatus("ok", "Model ready");
  } catch (err) {
    console.error(err);
    setStatus("down", "Model failed to load");
    modelPromise = null; // allow a retry on the next attempt
  }
  return landmarker;
}

function setStatus(state, label) {
  els.apiStatus.className = `status-pill ${state}`;
  els.apiStatus.innerHTML = `<span class="dot"></span> ${label}`;
}

// Before a clip is analyzed the panel shows a preview of what will be graded.
// With no clip yet, the run button and angle selector stay hidden.
function setResultsBlank(blank) {
  els.analyzeBtn.hidden = blank;
  els.angleSelect.hidden = blank;
  els.shotSelect.hidden = blank;
  els.analysisResult.hidden = true;
  els.resultsPlaceholder.hidden = false;
  const hint = document.getElementById("previewHint");
  if (hint) hint.hidden = !blank;
}

// List (from METRICS) of what the analysis grades — shown before any result.
function renderPreview() {
  const rows = METRICS.map((cfg) => `
    <li class="pv-row">
      <span class="pv-dot"></span>
      <div class="pv-text">
        <span class="pv-name">${cfg.label}</span>
        <span class="pv-desc">${cfg.desc}</span>
      </div>
    </li>`).join("");
  els.resultsPlaceholder.innerHTML = `
    <p class="ph-msg" id="phMsg" hidden></p>
    <div class="preview-intro">The analysis will grade your shot on</div>
    <ul class="preview-list">${rows}</ul>
    <div class="preview-hint" id="previewHint">Add a clip to begin</div>`;
}

/* ---------------- File handling ---------------- */
function showPreview(file) {
  currentFile = file;
  const url = URL.createObjectURL(file);
  const isVideo = file.type.startsWith("video/");

  poseFrames = [];
  lastResult = null;
  annotateKey = null;
  els.uploadEmpty.hidden = true;
  els.previewWrap.hidden = false;
  els.previewImg.hidden = isVideo;
  els.previewVideo.hidden = !isVideo;
  els.analysisResult.hidden = true;
  setResultsBlank(false);
  setPlaceholder("Press Run analysis to grade this shot.");
  clearOverlay();

  if (isVideo) {
    els.previewVideo.src = url;
    els.previewImg.removeAttribute("src");
  } else {
    els.previewImg.src = url;
    els.previewVideo.removeAttribute("src");
  }
  els.analyzeBtn.disabled = false;
  ensureModel(); // warm up in the background so analysis is ready on click
}

function resetUpload() {
  currentFile = null;
  poseFrames = [];
  lastResult = null;
  els.fileInput.value = "";
  els.uploadEmpty.hidden = false;
  els.previewWrap.hidden = true;
  els.analyzeBtn.disabled = true;
  setResultsBlank(true);
  setPlaceholder("");
  clearOverlay();
}

function handleFiles(files) {
  if (!files || !files.length) return;
  const file = files[0];
  if (!file.type.startsWith("image/") && !file.type.startsWith("video/")) {
    alert("Please upload an image or video file.");
    return;
  }
  showPreview(file);
}

/* ---------------- Drag & drop ---------------- */
els.browseBtn.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", (e) => handleFiles(e.target.files));
els.resetBtn.addEventListener("click", resetUpload);

["dragenter", "dragover"].forEach((evt) =>
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
  })
);
els.dropzone.addEventListener("drop", (e) => handleFiles(e.dataTransfer.files));

/* ---------------- Camera angle selector ---------------- */
// `auto` = set by auto-detection; a manual click turns the auto label off.
function setAngle(a, auto) {
  selectedAngle = a;
  els.angleSelect
    .querySelectorAll("button")
    .forEach((b) => b.classList.toggle("active", b.dataset.angle === a));
  const lbl = els.angleSelect.querySelector(".angle-lbl");
  if (lbl) lbl.textContent = auto ? "Camera angle (auto)" : "Camera angle";
}

els.angleSelect.querySelectorAll("button").forEach((btn) => {
  btn.addEventListener("click", () => {
    setAngle(btn.dataset.angle, false);
    if (lastResult) renderAnalysis(lastResult);
  });
});

/* ---------------- Shot-type selector ---------------- */
els.shotSelect.querySelectorAll("button").forEach((btn) => {
  btn.addEventListener("click", () => {
    selectedShot = btn.dataset.shot;
    els.shotSelect
      .querySelectorAll("button")
      .forEach((b) => b.classList.toggle("active", b === btn));
    if (lastResult) renderAnalysis(lastResult);
  });
});

// Effective target range for a metric given the selected shot type.
function goodFor(cfg) {
  const o = SHOT_TYPES[selectedShot];
  return (o && o[cfg.key]) || cfg.good;
}

// Is this metric reliable from the currently selected camera view?
function metricActive(cfg) {
  return cfg.views.includes("all") || cfg.views.includes(selectedAngle);
}

/* ---------------- Copy summary ---------------- */
function buildSummary() {
  if (!lastResult) return "";
  const lines = [
    `SenseiSnipe — ${els.scoreNum.textContent}/100 (${els.scoreVerdict.textContent})`,
    `${selectedShot} shot · ${selectedAngle}-on`,
    "",
  ];
  for (const cfg of METRICS) {
    const v = lastResult[cfg.key];
    if (!metricActive(cfg) || v == null) continue;
    const ev = evalMetric({ ...cfg, good: goodFor(cfg) }, v);
    lines.push(`${ev.state === "good" ? "✓" : "✗"} ${cfg.label}: ${ev.valueText}`);
  }
  lines.push("", "https://feliciakatzman.github.io/SenseiSnipe/");
  return lines.join("\n");
}

els.copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(buildSummary());
    els.copyBtn.textContent = "Copied!";
  } catch {
    els.copyBtn.textContent = "Copy failed";
  }
  setTimeout(() => (els.copyBtn.textContent = "Copy summary"), 1600);
});

/* ---------------- Shareable result card (PNG) ---------------- */
const TIER_COLOR = { good: "#43e08f", warn: "#ffcf5e", low: "#ff3b52", na: "#8ea6c8" };

function saveCard() {
  if (!lastResult) return;
  const W = 540, H = 760, s = 2;
  const cv = document.createElement("canvas");
  cv.width = W * s; cv.height = H * s;
  const c = cv.getContext("2d");
  c.scale(s, s);

  const bg = c.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, "#0b1626"); bg.addColorStop(1, "#050a12");
  c.fillStyle = bg; c.fillRect(0, 0, W, H);

  // Header
  c.fillStyle = "#eaf3ff"; c.font = "700 28px 'Space Grotesk', system-ui, sans-serif";
  c.fillText("SenseiSnipe", 36, 62);
  c.fillStyle = "#8ea6c8"; c.font = "600 13px Inter, system-ui, sans-serif";
  c.fillText(`${selectedShot.toUpperCase()} SHOT · ${selectedAngle.toUpperCase()}-ON`, 36, 86);

  // Score block
  const tier = lastScore >= 80 ? "good" : lastScore >= 60 ? "warn" : "low";
  c.fillStyle = TIER_COLOR[tier];
  c.font = "700 96px 'Space Grotesk', system-ui, sans-serif";
  c.fillText(String(lastScore), 36, 190);
  const sw = c.measureText(String(lastScore)).width;
  c.fillStyle = "#8ea6c8"; c.font = "600 20px Inter, system-ui, sans-serif";
  c.fillText("/ 100", 44 + sw, 190);
  c.fillStyle = "#eaf3ff"; c.font = "700 16px Inter, system-ui, sans-serif";
  c.fillText(verdictFor(lastScore).text.toUpperCase(), 44 + sw, 214);

  // Metric rows
  let y = 268;
  c.textBaseline = "alphabetic";
  for (const cfg of METRICS) {
    const v = lastResult[cfg.key];
    if (!metricActive(cfg) || v == null) continue;
    const ev = evalMetric({ ...cfg, good: goodFor(cfg) }, v);
    c.fillStyle = TIER_COLOR[ev.state] || "#8ea6c8";
    c.beginPath(); c.arc(46, y - 5, 6, 0, 2 * Math.PI); c.fill();
    c.fillStyle = "#c9d6ea"; c.font = "600 15px Inter, system-ui, sans-serif";
    c.fillText(cfg.label, 64, y);
    c.fillStyle = TIER_COLOR[ev.state] || "#eaf3ff";
    c.font = "700 16px 'Space Grotesk', system-ui, sans-serif";
    c.textAlign = "right"; c.fillText(ev.valueText, W - 36, y); c.textAlign = "left";
    y += 46;
  }

  // Footer
  c.fillStyle = "#6b7f9e"; c.font = "600 12px Inter, system-ui, sans-serif";
  c.fillText("feliciakatzman.github.io/SenseiSnipe", 36, H - 30);

  const a = document.createElement("a");
  a.href = cv.toDataURL("image/png");
  a.download = "senseisnipe-shot.png";
  a.click();
}

els.saveCardBtn.addEventListener("click", () => {
  saveCard();
  els.saveCardBtn.textContent = "Saved!";
  setTimeout(() => (els.saveCardBtn.textContent = "Save card"), 1600);
});

/* ---------------- Jump to a metric's key frame ---------------- */
els.feedbackList.addEventListener("click", (e) => {
  const li = e.target.closest(".fb-row.clickable");
  if (!li || li.dataset.time == null) return;
  const t = parseFloat(li.dataset.time);
  if (!isFinite(t)) return;
  annotateKey = li.dataset.key || null; // draw this metric's arc on the frame
  els.previewVideo.pause();
  els.previewVideo.currentTime = t; // the "seeked" listener redraws the pose
  els.previewVideo.scrollIntoView({ block: "center", behavior: "smooth" });
});

/* ---------------- Shot history (localStorage) ---------------- */
const HISTORY_KEY = "senseisnipe.history";

function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
  } catch {
    return [];
  }
}

function saveShot(rec) {
  const h = loadHistory();
  h.push(rec);
  while (h.length > 20) h.shift();
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(h));
  } catch {
    /* storage full / disabled — non-fatal */
  }
}

function scoreClass(s) {
  return s >= 60 ? "good" : s >= 40 ? "warn" : "bad";
}

function renderHistory() {
  const h = loadHistory();
  if (!h.length) {
    els.history.hidden = true;
    return;
  }
  els.history.hidden = false;

  // Trend insight: latest score vs the average of the shots before it.
  if (h.length >= 2) {
    const scoresAll = h.map((r) => r.score);
    const latest = scoresAll[scoresAll.length - 1];
    const prior = scoresAll.slice(0, -1);
    const avgPrior = prior.reduce((a, b) => a + b, 0) / prior.length;
    const delta = Math.round(latest - avgPrior);
    els.trendInsight.hidden = false;
    if (delta > 2) {
      els.trendInsight.className = "trend-insight up";
      els.trendInsight.textContent = `▲ Up ${delta} pts vs your average over ${prior.length} shots`;
    } else if (delta < -2) {
      els.trendInsight.className = "trend-insight down";
      els.trendInsight.textContent = `▼ Down ${-delta} pts vs your average over ${prior.length} shots`;
    } else {
      els.trendInsight.className = "trend-insight";
      els.trendInsight.textContent = `Holding steady vs your average over ${prior.length} shots`;
    }
  } else {
    els.trendInsight.hidden = true;
  }

  // Sparkline of scores over time.
  const scores = h.map((r) => r.score);
  const n = scores.length;
  const pts = scores
    .map((s, i) => {
      const x = n === 1 ? 150 : (i / (n - 1)) * 296 + 2;
      const y = 56 - (s / 100) * 52;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const lastX = n === 1 ? 150 : 298;
  const lastY = 56 - (scores[n - 1] / 100) * 52;
  els.sparkline.innerHTML =
    `<polyline points="${pts}" fill="none" stroke="var(--brand)" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>` +
    `<circle cx="${lastX}" cy="${lastY.toFixed(1)}" r="3" fill="var(--accent)"/>`;

  // Most-recent-first list.
  els.historyList.innerHTML = h
    .slice()
    .reverse()
    .map((r) => {
      const d = new Date(r.t);
      const when = `${d.toLocaleDateString()} ${d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
      return `
        <li class="hist-row">
          <span class="hist-score ${scoreClass(r.score)}">${r.score}</span>
          <span class="hist-meta">
            <span class="hist-shot">${r.shot} · ${r.angle}-on</span>
            <span class="hist-date">${when}</span>
          </span>
        </li>`;
    })
    .join("");
}

els.clearHistoryBtn.addEventListener("click", () => {
  try {
    localStorage.removeItem(HISTORY_KEY);
  } catch {
    /* ignore */
  }
  renderHistory();
});

/* ---------------- Overlay drawing ---------------- */
function activeMediaEl() {
  return els.previewImg.hidden ? els.previewVideo : els.previewImg;
}

function syncCanvasSize() {
  const el = activeMediaEl();
  const w = el.clientWidth;
  const h = el.clientHeight;
  if (w && h && (els.overlay.width !== w || els.overlay.height !== h)) {
    els.overlay.width = w;
    els.overlay.height = h;
  }
}

function clearOverlay() {
  ctx.clearRect(0, 0, els.overlay.width, els.overlay.height);
}

function drawSkeleton(landmarks) {
  syncCanvasSize();
  clearOverlay();
  if (!landmarks) return;
  drawingUtils.drawConnectors(landmarks, PoseLandmarker.POSE_CONNECTIONS, {
    color: "#3d9bff",
    lineWidth: 4,
  });
  drawingUtils.drawLandmarks(landmarks, {
    color: "#8af1ff",
    fillColor: "#8af1ff",
    lineWidth: 1,
    radius: 4,
  });
}

/* ---------------- Synced replay of cached poses ---------------- */
// Linear blend between two poses so the overlay is smooth at any video frame,
// even though poses are only cached at SAMPLE_FPS.
function lerpPose(a, b, u) {
  const out = new Array(a.length);
  for (let i = 0; i < a.length; i++) {
    out[i] = {
      x: a[i].x + (b[i].x - a[i].x) * u,
      y: a[i].y + (b[i].y - a[i].y) * u,
      z: (a[i].z || 0) + ((b[i].z || 0) - (a[i].z || 0)) * u,
      visibility: a[i].visibility,
    };
  }
  return out;
}

// Interpolated pose at time t (seconds). Brackets t between the two nearest
// cached frames and blends them, so the skeleton tracks the body every frame.
function poseAtTime(t) {
  const n = poseFrames.length;
  if (!n) return null;
  if (t <= poseFrames[0].t) return poseFrames[0].landmarks;
  if (t >= poseFrames[n - 1].t) return poseFrames[n - 1].landmarks;
  let lo = 0, hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (poseFrames[mid].t < t) lo = mid + 1;
    else hi = mid;
  }
  const b = poseFrames[lo], a = poseFrames[lo - 1];
  const span = b.t - a.t || 1e-6;
  return lerpPose(a.landmarks, b.landmarks, clamp((t - a.t) / span, 0, 1));
}

function drawAtVideoTime(t) {
  if (processing || !poseFrames.length) return;
  const lm = poseAtTime(t);
  drawSkeleton(lm);
  // Only annotate on a paused/jumped frame, not during playback.
  if (annotateKey && lm && els.previewVideo.paused) drawAnnotation(annotateKey, lm);
}

/* ---------------- Annotated angle arcs on the key frame ---------------- */
function angle2d(a, v, c) {
  let d = Math.abs(Math.atan2(a.y - v.y, a.x - v.x) - Math.atan2(c.y - v.y, c.x - v.x)) * 180 / Math.PI;
  if (d > 180) d = 360 - d;
  return d;
}

function drawAnnotation(key, L) {
  const W = els.overlay.width, H = els.overlay.height;
  const P = (i) => ({ x: L[i].x * W, y: L[i].y * H });
  const AMBER = "#ffcf5e";
  ctx.save();
  ctx.lineWidth = 3;
  ctx.strokeStyle = AMBER;
  ctx.fillStyle = AMBER;

  const line = (a, b) => { ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); };
  const ring = (p, r) => { ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 2 * Math.PI); ctx.stroke(); };
  const label = (text, x, y) => {
    ctx.font = "bold 15px Inter, system-ui, sans-serif";
    ctx.lineWidth = 4; ctx.strokeStyle = "rgba(4,10,20,0.75)";
    ctx.strokeText(text, x, y);
    ctx.fillStyle = AMBER; ctx.fillText(text, x, y);
    ctx.strokeStyle = AMBER; ctx.lineWidth = 3;
  };
  const arc = (a, v, c, text) => {
    const r = Math.max(26, W * 0.05);
    const a1 = Math.atan2(a.y - v.y, a.x - v.x);
    const a2 = Math.atan2(c.y - v.y, c.x - v.x);
    let diff = a2 - a1;
    while (diff <= -Math.PI) diff += 2 * Math.PI;
    while (diff > Math.PI) diff -= 2 * Math.PI;
    ctx.beginPath(); ctx.arc(v.x, v.y, r, a1, a1 + diff, diff < 0); ctx.stroke();
    ctx.globalAlpha = 0.18;
    ctx.beginPath(); ctx.moveTo(v.x, v.y); ctx.arc(v.x, v.y, r, a1, a1 + diff, diff < 0); ctx.closePath(); ctx.fill();
    ctx.globalAlpha = 1;
    const mid = a1 + diff / 2;
    label(text, v.x + Math.cos(mid) * (r + 8) - 8, v.y + Math.sin(mid) * (r + 8));
  };

  switch (key) {
    case "knee": {
      const angL = angle2d(P(LM.L_HIP), P(LM.L_KN), P(LM.L_AN));
      const angR = angle2d(P(LM.R_HIP), P(LM.R_KN), P(LM.R_AN));
      const R = angR < angL;
      arc(P(R ? LM.R_HIP : LM.L_HIP), P(R ? LM.R_KN : LM.L_KN), P(R ? LM.R_AN : LM.L_AN),
        `${Math.round(180 - (R ? angR : angL))}°`);
      break;
    }
    case "follow": {
      const R = L[LM.R_WR].y < L[LM.L_WR].y;
      const sh = P(R ? LM.R_SH : LM.L_SH), el = P(R ? LM.R_EL : LM.L_EL), wr = P(R ? LM.R_WR : LM.L_WR);
      arc(sh, el, wr, `${Math.round(angle2d(sh, el, wr))}°`);
      break;
    }
    case "rotation":
      line(P(LM.L_SH), P(LM.R_SH));
      line(P(LM.L_HIP), P(LM.R_HIP));
      break;
    case "stance":
      line(P(LM.L_AN), P(LM.R_AN));
      break;
    case "weight": {
      const hipC = { x: (P(LM.L_HIP).x + P(LM.R_HIP).x) / 2, y: (P(LM.L_HIP).y + P(LM.R_HIP).y) / 2 };
      line(hipC, { x: hipC.x, y: Math.max(P(LM.L_AN).y, P(LM.R_AN).y) });
      ring(P(LM.L_AN), 8); ring(P(LM.R_AN), 8);
      break;
    }
    case "wristspeed": {
      const R = L[LM.R_WR].y < L[LM.L_WR].y;
      ring(P(R ? LM.R_WR : LM.L_WR), Math.max(12, W * 0.025));
      break;
    }
  }
  ctx.restore();
}

const supportsVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
let playbackRunning = false;

// requestVideoFrameCallback gives the exact presented-frame time (best sync);
// fall back to requestAnimationFrame (per display frame) when it's missing.
function playbackTickVFC(_now, metadata) {
  drawAtVideoTime(metadata.mediaTime);
  if (playbackRunning && !els.previewVideo.paused && !els.previewVideo.ended) {
    els.previewVideo.requestVideoFrameCallback(playbackTickVFC);
  } else {
    playbackRunning = false;
  }
}
function playbackTickRAF() {
  drawAtVideoTime(els.previewVideo.currentTime);
  if (playbackRunning && !els.previewVideo.paused && !els.previewVideo.ended) {
    requestAnimationFrame(playbackTickRAF);
  } else {
    playbackRunning = false;
  }
}

els.previewVideo.addEventListener("play", () => {
  annotateKey = null; // no arc during playback
  if (!poseFrames.length || playbackRunning) return;
  playbackRunning = true;
  if (supportsVFC) els.previewVideo.requestVideoFrameCallback(playbackTickVFC);
  else requestAnimationFrame(playbackTickRAF);
});
["pause", "ended"].forEach((evt) =>
  els.previewVideo.addEventListener(evt, () => {
    playbackRunning = false;
    drawAtVideoTime(els.previewVideo.currentTime);
  })
);
els.previewVideo.addEventListener("seeked", () =>
  drawAtVideoTime(els.previewVideo.currentTime)
);

/* ---------------- Geometry helpers ---------------- */
function angle(a, b, c) {
  const ab = { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
  const cb = { x: c.x - b.x, y: c.y - b.y, z: c.z - b.z };
  const dot = ab.x * cb.x + ab.y * cb.y + ab.z * cb.z;
  const m1 = Math.hypot(ab.x, ab.y, ab.z);
  const m2 = Math.hypot(cb.x, cb.y, cb.z);
  if (!m1 || !m2) return 0;
  return (Math.acos(Math.max(-1, Math.min(1, dot / (m1 * m2)))) * 180) / Math.PI;
}
function dist2d(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}
function dist3d(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}
function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

// Static per-frame mechanics from one pose. `W` = world landmarks (metres),
// `N` = normalized landmarks.
function poseMechanics(W, N) {
  const kneeL = angle(W[LM.L_HIP], W[LM.L_KN], W[LM.L_AN]);
  const kneeR = angle(W[LM.R_HIP], W[LM.R_KN], W[LM.R_AN]);
  const knee = (kneeL + kneeR) / 2;

  const shoulderW = dist3d(W[LM.L_SH], W[LM.R_SH]) || 1e-6;
  const stance = dist3d(W[LM.L_AN], W[LM.R_AN]) / shoulderW;

  const shVec = { x: W[LM.R_SH].x - W[LM.L_SH].x, z: W[LM.R_SH].z - W[LM.L_SH].z };
  const hipVec = { x: W[LM.R_HIP].x - W[LM.L_HIP].x, z: W[LM.R_HIP].z - W[LM.L_HIP].z };
  let twist =
    Math.abs(Math.atan2(shVec.z, shVec.x) - Math.atan2(hipVec.z, hipVec.x)) *
    (180 / Math.PI);
  if (twist > 180) twist = 360 - twist;
  if (twist > 90) twist = 180 - twist;

  const raisedRight = N[LM.R_WR].y < N[LM.L_WR].y;
  const armExt = raisedRight
    ? angle(W[LM.R_SH], W[LM.R_EL], W[LM.R_WR])
    : angle(W[LM.L_SH], W[LM.L_EL], W[LM.L_WR]);

  return { knee, stance, twist, armExt };
}

function frameNearest(frames, t) {
  let best = frames[0], bd = Infinity;
  for (const f of frames) {
    const d = Math.abs(f.t - t);
    if (d < bd) { bd = d; best = f; }
  }
  return best;
}

// Weight transfer: how far the hip-centre sits toward the FRONT foot at the
// release frame, 0% (back foot) to 100% (front foot). The front foot is the one
// in the direction the hips travel over the clip. Uses normalized image x
// (best side-on, where the ankles are separated horizontally).
function computeWeightTransfer(frames, releaseT) {
  if (frames.length < 2) return null;
  const hipX = (L) => (L[LM.L_HIP].x + L[LM.R_HIP].x) / 2;
  const dir =
    Math.sign(hipX(frames[frames.length - 1].landmarks) - hipX(frames[0].landmarks)) || 1;

  const L = frameNearest(frames, releaseT).landmarks;
  const ax = L[LM.L_AN].x, bx = L[LM.R_AN].x;
  const front = dir >= 0 ? Math.max(ax, bx) : Math.min(ax, bx);
  const back = dir >= 0 ? Math.min(ax, bx) : Math.max(ax, bx);
  const span = front - back;
  if (Math.abs(span) < 1e-4) return null; // feet not separated (e.g. front-on)
  return clamp(((hipX(L) - back) / span) * 100, 0, 100);
}

// Kinetic sequence: do the hips reach peak speed before the hands?
// (proximal-to-distal). Returns true if body leads hands.
function computeSequence(frames) {
  if (frames.length < 3) return null;
  // Pick the active wrist = the one that travels the most.
  let pathL = 0, pathR = 0;
  for (let i = 1; i < frames.length; i++) {
    pathL += dist2d(frames[i].landmarks[LM.L_WR], frames[i - 1].landmarks[LM.L_WR]);
    pathR += dist2d(frames[i].landmarks[LM.R_WR], frames[i - 1].landmarks[LM.R_WR]);
  }
  const wr = pathR >= pathL ? LM.R_WR : LM.L_WR;

  let hipPeak = 0, hipT = 0, wrPeak = 0, wrT = 0;
  const hipCentre = (L) => ({
    x: (L[LM.L_HIP].x + L[LM.R_HIP].x) / 2,
    y: (L[LM.L_HIP].y + L[LM.R_HIP].y) / 2,
  });
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1], b = frames[i];
    const dt = b.t - a.t || 1e-3;
    const hipS = dist2d(hipCentre(b.landmarks), hipCentre(a.landmarks)) / dt;
    const wS = dist2d(b.landmarks[wr], a.landmarks[wr]) / dt;
    if (hipS > hipPeak) { hipPeak = hipS; hipT = b.t; }
    if (wS > wrPeak) { wrPeak = wS; wrT = b.t; }
  }
  return hipT <= wrT;
}

// Auto-detect camera view from 3D shoulder geometry. Side-on: the shoulders
// are separated in depth (z); front-on: separated across the image (x).
function detectCameraAngle(frames) {
  const ratios = [];
  for (const f of frames) {
    const W = f.world;
    if (!W) continue;
    const xs = Math.abs(W[LM.L_SH].x - W[LM.R_SH].x);
    const zs = Math.abs(W[LM.L_SH].z - W[LM.R_SH].z);
    if (xs + zs < 1e-6) continue;
    ratios.push(zs / (xs + zs));
  }
  if (!ratios.length) return null;
  ratios.sort((a, b) => a - b);
  const median = ratios[Math.floor(ratios.length / 2)];
  return median > 0.5 ? "side" : "front";
}

// Peak wrist speed at release. The coarse pass finds the release moment; we
// then re-sample a short window around it at fine time steps for a truer read
// of the fast wrist snap (which the 15 fps coarse pass under-samples).
async function measureWristSpeed(v, frames, dur) {
  if (frames.length < 3) return null;

  // Active wrist = the one that travels most (in 3D).
  let pathL = 0, pathR = 0;
  for (let i = 1; i < frames.length; i++) {
    pathL += dist3d(frames[i].world[LM.L_WR], frames[i - 1].world[LM.L_WR]);
    pathR += dist3d(frames[i].world[LM.R_WR], frames[i - 1].world[LM.R_WR]);
  }
  const wr = pathR >= pathL ? LM.R_WR : LM.L_WR;

  // Coarse release time = frame of max wrist speed.
  let releaseT = frames[Math.floor(frames.length / 2)].t, best = 0;
  for (let i = 1; i < frames.length; i++) {
    const dt = frames[i].t - frames[i - 1].t || 1e-3;
    const s = dist3d(frames[i].world[wr], frames[i - 1].world[wr]) / dt;
    if (s > best) { best = s; releaseT = frames[i].t; }
  }

  // Dense re-sample around the release window.
  const half = 0.14; // seconds each side
  const N = 9;
  const dense = [];
  for (let i = 0; i < N; i++) {
    const t = clamp(releaseT - half + 2 * half * (i / (N - 1)), 0, dur);
    await seekTo(v, t);
    const res = landmarker.detect(v);
    if (res.worldLandmarks && res.worldLandmarks.length) {
      dense.push({ t, w: res.worldLandmarks[0][wr] });
    }
    showProgress(0.9 + 0.1 * ((i + 1) / N), "Refining release…");
  }

  let peak = 0;
  for (let i = 1; i < dense.length; i++) {
    const dt = dense[i].t - dense[i - 1].t || 1e-3;
    const s = dist3d(dense[i].w, dense[i - 1].w) / dt;
    if (s > peak) peak = s;
  }
  return { peak, releaseT };
}

/* ---------------- Metric evaluation (basis of comparison) ---------------- */
function fmtVal(cfg, v) {
  if (cfg.unit === "× sh") return `${v.toFixed(1)}× sh`;
  if (cfg.unit === "%") return `${Math.round(v)}%`;
  if (cfg.unit === "°") return `${Math.round(v)}°`;
  if (cfg.unit === "m/s") return `${v.toFixed(1)} m/s`;
  return String(Math.round(v));
}

// 3-tier scoring to match the 🟢/🟡/🔴 bands: good ≥ 80% of target, needs-work
// 60–80%, low < 60%.
function tierState(score) {
  return score >= 80 ? "good" : score >= 60 ? "warn" : "low";
}

function evalMetric(cfg, value) {
  if (value == null) return { state: "na" };
  if (cfg.bool) {
    return {
      state: value ? "good" : "low",
      score: value ? 100 : 30,
      valueText: value ? "Hips lead hands" : "Out of sequence",
    };
  }
  const [lo, hi] = cfg.good;
  let score;
  if (value >= lo && value <= hi) score = 100;
  else {
    const d = value < lo ? lo - value : value - hi;
    score = clamp(100 - (d / cfg.soft) * 100, 0, 99);
  }
  return { state: tierState(score), score, valueText: fmtVal(cfg, value) };
}

function verdictFor(score) {
  if (score >= 80) return { text: "Strong shot", cls: "" };
  if (score >= 60) return { text: "Solid — a few fixes", cls: "" };
  if (score >= 40) return { text: "Needs work", cls: "warn" };
  return { text: "Major flaws to fix", cls: "bad" };
}

/* ---------------- Analysis ---------------- */
els.analyzeBtn.addEventListener("click", runAnalysis);

async function runAnalysis() {
  if (!currentFile || processing) return;
  setBusy(true);
  try {
    await ensureModel();
    if (!landmarker) {
      setPlaceholder("Model failed to load — check your connection and retry.");
      return;
    }
    const isVideo = currentFile.type.startsWith("video/");
    const result = isVideo ? await analyzeVideo() : await analyzeImage();
    if (!result) {
      showNoPose();
      return;
    }
    if (result._angle) setAngle(result._angle, true);
    lastResult = result;
    renderAnalysis(result);
    saveShot({ t: Date.now(), score: lastScore, shot: selectedShot, angle: selectedAngle });
    renderHistory();
  } catch (err) {
    console.error(err);
    setPlaceholder("Something went wrong during analysis. Check the console.");
    els.analysisResult.hidden = true;
    els.resultsPlaceholder.hidden = false;
  } finally {
    setBusy(false);
  }
}

async function analyzeImage() {
  if (!els.previewImg.complete) {
    await new Promise((r) => (els.previewImg.onload = r));
  }
  const res = landmarker.detect(els.previewImg);
  if (!res.worldLandmarks || !res.worldLandmarks.length) return null;
  drawSkeleton(res.landmarks[0]);
  const m = poseMechanics(res.worldLandmarks[0], res.landmarks[0]);
  // Motion-based metrics need a video. Knee reported as flexion (180° − joint).
  return {
    knee: 180 - m.knee, stance: m.stance, rotation: m.twist, follow: m.armExt,
    weight: null, sequence: null, wristspeed: null,
  };
}

async function analyzeVideo() {
  const v = els.previewVideo;
  v.pause();
  const dur = v.duration;
  if (!isFinite(dur) || dur <= 0) return null;

  processing = true;
  showProgress(0);

  const count = Math.max(2, Math.ceil(dur * SAMPLE_FPS));
  const frames = [];
  const samples = [];

  // Coarse pass across the whole clip (0–90% of the progress bar).
  for (let i = 0; i < count; i++) {
    const t = (dur * i) / (count - 1);
    await seekTo(v, t);
    const res = landmarker.detect(v);
    if (res.landmarks && res.landmarks.length) {
      frames.push({ t, landmarks: res.landmarks[0], world: res.worldLandmarks[0] });
      samples.push(poseMechanics(res.worldLandmarks[0], res.landmarks[0]));
    }
    showProgress(0.9 * ((i + 1) / count));
  }

  poseFrames = frames;

  if (!samples.length) {
    processing = false;
    hideProgress();
    return null;
  }

  // Dense pass around the release for a truer wrist snap (90–100%).
  const ws = await measureWristSpeed(v, frames, dur);
  const detectedAngle = detectCameraAngle(frames);

  processing = false;
  hideProgress();

  await seekTo(v, 0);
  drawAtVideoTime(0);

  // Find which frame produced each aggregate, so a metric row can jump there.
  let iKnee = 0, iStance = 0, iRot = 0, iFollow = 0;
  samples.forEach((s, i) => {
    if (s.knee < samples[iKnee].knee) iKnee = i;
    if (s.stance > samples[iStance].stance) iStance = i;
    if (s.twist > samples[iRot].twist) iRot = i;
    if (s.armExt > samples[iFollow].armExt) iFollow = i;
  });
  const release = ws ? ws.releaseT : frames[Math.floor(frames.length / 2)].t;
  const keyTimes = {
    knee: frames[iKnee].t,
    stance: frames[iStance].t,
    rotation: frames[iRot].t,
    follow: frames[iFollow].t,
    wristspeed: release,
    weight: release,
    sequence: release,
  };

  // Detection confidence: mean visibility of the key joints across the clip.
  const keyIdx = [11, 12, 15, 16, 23, 24, 25, 26, 27, 28];
  let vsum = 0, vn = 0;
  for (const f of frames) {
    for (const k of keyIdx) {
      const vis = f.landmarks[k].visibility;
      if (typeof vis === "number") { vsum += vis; vn++; }
    }
  }
  const quality = vn ? vsum / vn : 1;

  // Aggregate across the motion. Knee is reported as flexion (180° − joint
  // angle), so deepest bend = the largest flexion at the min-joint-angle frame.
  return {
    knee: 180 - Math.min(...samples.map((s) => s.knee)),
    stance: Math.max(...samples.map((s) => s.stance)),
    rotation: Math.max(...samples.map((s) => s.twist)),
    follow: Math.max(...samples.map((s) => s.armExt)),
    weight: computeWeightTransfer(frames, release),
    sequence: computeSequence(frames),
    wristspeed: ws ? ws.peak : null,
    _angle: detectedAngle,
    _keyTimes: keyTimes,
    _quality: quality,
  };
}

function seekTo(video, t) {
  return new Promise((resolve) => {
    const onSeeked = () => {
      video.removeEventListener("seeked", onSeeked);
      resolve();
    };
    video.addEventListener("seeked", onSeeked);
    video.currentTime = Math.min(Math.max(0, t), video.duration - 0.001);
  });
}

/* ---------------- Rendering: scorecard + feedback ---------------- */
function pct(cfg, x) {
  const [a, b] = cfg.disp;
  return clamp(((x - a) / (b - a)) * 100, 0, 100);
}

function rowHTML(cfg, value, ev) {
  const sym = ev.state === "good" ? "✓" : ev.state === "warn" ? "!" : "✕";
  let bar = "";
  if (!cfg.bool) {
    const left = pct(cfg, cfg.good[0]);
    const width = pct(cfg, cfg.good[1]) - left;
    const marker = pct(cfg, value);
    const target = `Target: ${fmtVal(cfg, cfg.good[0])}–${fmtVal(cfg, cfg.good[1])}`;
    bar = `
      <div class="fb-bar">
        <div class="fb-band" style="left:${left}%;width:${width}%"></div>
        <div class="fb-marker" style="left:${marker}%"></div>
      </div>
      <div class="fb-target">${target}</div>`;
  }
  const tip = ev.state !== "good" ? `<div class="fb-tip">Tip: ${cfg.tip}</div>` : "";
  return `
    <li class="fb-row ${ev.state}">
      <span class="fb-status">${sym}</span>
      <div class="fb-main">
        <div class="fb-top">
          <span class="fb-name">${cfg.label}</span>
          <span class="fb-value">${ev.valueText}</span>
        </div>
        ${bar}
        ${tip}
      </div>
    </li>`;
}

function rowNA(cfg, reason) {
  return `
    <li class="fb-row na">
      <span class="fb-status">–</span>
      <div class="fb-main">
        <div class="fb-top"><span class="fb-name">${cfg.label}</span></div>
        <div class="fb-na-reason">${reason}</div>
      </div>
    </li>`;
}

function renderAnalysis(result) {
  els.resultsPlaceholder.hidden = true;
  els.analysisResult.hidden = false;

  let totalW = 0, totalS = 0;
  let worst = null; // lowest-scoring non-good metric → "what to work on"
  const rows = [];
  for (const cfg of METRICS) {
    const value = result[cfg.key];
    if (!metricActive(cfg)) {
      rows.push(rowNA(cfg, "Not reliable from this camera view."));
      continue;
    }
    if (value == null) {
      rows.push(rowNA(cfg, "Needs a video clip (motion required)."));
      continue;
    }
    const eff = { ...cfg, good: goodFor(cfg) };
    const ev = evalMetric(eff, value);
    const w = WEIGHTS[cfg.key] || 1;
    totalW += w;
    totalS += ev.score * w;
    if (ev.state !== "good" && (!worst || ev.score < worst.score)) {
      worst = { cfg, score: ev.score };
    }
    rows.push(rowHTML(eff, value, ev));
  }
  els.feedbackList.innerHTML = rows.join("");
  renderDrill(worst, result._quality);
  // Stagger the rows, and make rows with a known key frame clickable-to-jump.
  const keyTimes = result._keyTimes;
  [...els.feedbackList.children].forEach((li, i) => {
    li.style.animationDelay = `${i * 65}ms`;
    const t = keyTimes && keyTimes[METRICS[i].key];
    if (t != null && !li.classList.contains("na")) {
      li.classList.add("clickable");
      li.dataset.time = t;
      li.dataset.key = METRICS[i].key;
    }
  });
  els.jumpHint.hidden = !keyTimes;

  const score = totalW ? Math.round(totalS / totalW) : 0;
  lastScore = score;
  const verdict = verdictFor(score);
  countUp(els.scoreNum, score);
  els.scoreVerdict.textContent = verdict.text;
  els.scorecard.className = `scorecard ${verdict.cls}`;
}

// "What to work on" drill (from the weakest metric) + a low-confidence warning.
function renderDrill(worst, quality) {
  if (quality != null && quality < 0.6) {
    els.qualityBanner.hidden = false;
    els.qualityBanner.textContent =
      "⚠ Low detection confidence — film full-body, side-on, in good light for more reliable numbers.";
  } else {
    els.qualityBanner.hidden = true;
  }

  if (worst) {
    els.drillCard.hidden = false;
    els.drillCard.innerHTML =
      `<span class="drill-label">Work on this</span>` +
      `<span class="drill-metric">${worst.cfg.label}</span>` +
      `<span class="drill-text">${worst.cfg.drill}</span>`;
  } else {
    els.drillCard.hidden = true;
  }
}

// Animate a number from 0 up to `target` (broadcast score reveal).
function countUp(el, target, ms = 900) {
  const start = performance.now();
  function tick(now) {
    const t = Math.min(1, (now - start) / ms);
    const eased = 1 - Math.pow(1 - t, 3); // ease-out cubic
    el.textContent = Math.round(target * eased);
    if (t < 1) requestAnimationFrame(tick);
    else el.textContent = target;
  }
  requestAnimationFrame(tick);
}

/* ---------------- Progress UI ---------------- */
function showProgress(frac, label) {
  els.progress.hidden = false;
  const pctV = Math.round(frac * 100);
  els.progressFill.style.width = `${pctV}%`;
  els.progressLabel.textContent = `${label || "Estimating pose…"} ${pctV}%`;
}
function hideProgress() {
  els.progress.hidden = true;
  els.progressFill.style.width = "0%";
}

/* ---------------- Misc UI ---------------- */
function setBusy(busy) {
  els.analyzeBtn.disabled = busy;
  els.analyzeBtn.textContent = busy ? "Analyzing…" : "Run analysis";
}

function setPlaceholder(text) {
  const p = document.getElementById("phMsg");
  if (!p) return;
  p.textContent = text || "";
  p.hidden = !text;
}

function showNoPose() {
  els.analysisResult.hidden = true;
  els.resultsPlaceholder.hidden = false;
  setPlaceholder("No pose detected — try a clearer, full-body shot.");
}

setStatus("ok", "Ready");
renderPreview();
setResultsBlank(true);
renderHistory();
