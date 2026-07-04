/* ==========================================================================
   AFFECT — real-time facial emotion scanner
   Runs entirely client-side using @vladmandic/face-api (TensorFlow.js).
   ========================================================================== */

const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model';

const EMOTIONS = [
  { key: 'angry',    label: 'ANGRY',    glyph: '>:(', color: '#ef6a6a' },
  { key: 'disgusted', label: 'DISGUST', glyph: 'eww', color: '#8fd15c' },
  { key: 'fearful',  label: 'FEAR',     glyph: 'o_o', color: '#b28aef' },
  { key: 'happy',    label: 'HAPPY',    glyph: ':)',  color: '#f2d95a' },
  { key: 'neutral',  label: 'NEUTRAL',  glyph: ':|',  color: '#8b96a3' },
  { key: 'sad',      label: 'SAD',      glyph: ':(',  color: '#6aa9ef' },
  { key: 'surprised',label: 'SURPRISE', glyph: ':O',  color: '#4fd8c4' },
];

// Smoothing: exponential moving average factor. Lower = smoother/slower, higher = snappier.
const SMOOTHING_ALPHA = 0.28;
// How many consecutive no-face frames before we consider signal lost.
const LOST_SIGNAL_FRAMES = 8;
// Detector input size — larger is more accurate, smaller is faster.
const DETECTOR_INPUT_SIZE = 320;
const DETECTOR_SCORE_THRESHOLD = 0.5;

const els = {
  video: document.getElementById('video'),
  overlay: document.getElementById('overlay'),
  modelStatus: document.getElementById('modelStatus'),
  fpsChip: document.getElementById('fpsChip'),
  resChip: document.getElementById('resChip'),
  idlePlaceholder: document.getElementById('idlePlaceholder'),
  idleText: document.getElementById('idleText'),
  confidenceFill: document.getElementById('confidenceFill'),
  confidenceValue: document.getElementById('confidenceValue'),
  dominantTag: document.getElementById('dominantTag'),
  emotionList: document.getElementById('emotionList'),
  stabilityFill: document.getElementById('stabilityFill'),
  toggleCamBtn: document.getElementById('toggleCamBtn'),
  scanSweep: document.getElementById('scanSweep'),
};

const ctx = els.overlay.getContext('2d');

let smoothedScores = Object.fromEntries(EMOTIONS.map(e => [e.key, 0]));
let stabilityHistory = [];
let framesSinceFace = LOST_SIGNAL_FRAMES;
let paused = false;
let stream = null;
let rafId = null;
let fpsLast = performance.now();
let fpsFrames = 0;

/* ---------------- build emotion rows ---------------- */
function buildEmotionRows() {
  els.emotionList.innerHTML = '';
  EMOTIONS.forEach(e => {
    const li = document.createElement('li');
    li.className = 'emotion-row';
    li.id = `row-${e.key}`;
    li.innerHTML = `
      <div class="emotion-row-top">
        <span class="emotion-name">${e.label} <span class="emotion-glyph">${e.glyph}</span></span>
        <span class="emotion-value" id="val-${e.key}">0%</span>
      </div>
      <div class="emotion-track"><div class="emotion-fill" id="fill-${e.key}" style="background:${e.color}"></div></div>
    `;
    els.emotionList.appendChild(li);
  });
}
buildEmotionRows();

/* ---------------- status helpers ---------------- */
function setModelStatus(state, text) {
  const dotClass = state === 'ready' ? 'dot-live' : state === 'error' ? 'dot-off' : 'dot-pending';
  els.modelStatus.innerHTML = `<span class="dot ${dotClass}"></span>${text}`;
}

function setIdle(text) {
  if (text) {
    els.idleText.textContent = text;
    els.idlePlaceholder.classList.remove('hidden');
  } else {
    els.idlePlaceholder.classList.add('hidden');
  }
}

/* ---------------- model loading ---------------- */
async function loadModels() {
  setModelStatus('pending', 'loading model');
  await Promise.all([
    faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
    faceapi.nets.faceLandmark68TinyNet.loadFromUri(MODEL_URL),
    faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL),
  ]);
  setModelStatus('ready', 'model ready');
}

/* ---------------- webcam ---------------- */
async function startWebcam() {
  setIdle('Requesting camera access…');
  stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: 'user' },
    audio: false,
  });
  els.video.srcObject = stream;
  await new Promise(resolve => { els.video.onloadedmetadata = resolve; });
  els.video.play();
  els.video.classList.add('ready');

  const w = els.video.videoWidth, h = els.video.videoHeight;
  els.overlay.width = w;
  els.overlay.height = h;
  els.resChip.textContent = `${w}×${h}`;
  setIdle(null);
}

/* ---------------- drawing ---------------- */
function drawHUD(detection, dominantKey, dominantColor, dominantPct) {
  const { width, height } = els.overlay;
  ctx.clearRect(0, 0, width, height);
  if (!detection) return;

  const box = detection.detection.box;
  const x = box.x, y = box.y, w = box.width, h = box.height;

  ctx.save();
  ctx.strokeStyle = dominantColor;
  ctx.lineWidth = 2;
  ctx.shadowColor = dominantColor;
  ctx.shadowBlur = 10;

  // corner-bracket style box (matches reticle language) instead of a solid rectangle
  const cl = Math.min(28, w * 0.22);
  ctx.beginPath();
  // top-left
  ctx.moveTo(x, y + cl); ctx.lineTo(x, y); ctx.lineTo(x + cl, y);
  // top-right
  ctx.moveTo(x + w - cl, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + cl);
  // bottom-right
  ctx.moveTo(x + w, y + h - cl); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - cl, y + h);
  // bottom-left
  ctx.moveTo(x + cl, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - cl);
  ctx.stroke();
  ctx.restore();

  // landmarks (subtle)
  if (detection.landmarks) {
    ctx.save();
    ctx.fillStyle = dominantColor;
    ctx.globalAlpha = 0.55;
    detection.landmarks.positions.forEach(p => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 1.2, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  }

  // HUD label callout — drawn mirrored-safe by un-flipping text
  const labelText = `${dominantKey.toUpperCase()}  ${dominantPct}%`;
  ctx.save();
  ctx.font = "600 15px 'Space Grotesk', sans-serif";
  const textW = ctx.measureText(labelText).width;
  const padX = 10, padY = 7;
  const boxW = textW + padX * 2, boxH = 26;
  let labelX = x;
  let labelY = y - boxH - 8;
  if (labelY < 0) labelY = y + h + 8;

  // translate to un-mirror text (canvas itself is CSS-flipped via scaleX(-1) on the element)
  ctx.translate(labelX + boxW, labelY);
  ctx.scale(-1, 1);

  ctx.fillStyle = 'rgba(10,12,16,0.85)';
  ctx.strokeStyle = dominantColor;
  ctx.lineWidth = 1;
  roundRect(ctx, 0, 0, boxW, boxH, 6);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = dominantColor;
  ctx.textBaseline = 'middle';
  ctx.fillText(labelText, padX, boxH / 2 + 1);
  ctx.restore();

  // connecting tick from label to box
  ctx.save();
  ctx.strokeStyle = dominantColor;
  ctx.globalAlpha = 0.6;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  if (labelY < y) {
    ctx.moveTo(x + 6, labelY + boxH);
    ctx.lineTo(x + 6, y);
  } else {
    ctx.moveTo(x + 6, y + h);
    ctx.lineTo(x + 6, labelY);
  }
  ctx.stroke();
  ctx.restore();
}

function roundRect(c, x, y, w, h, r) {
  c.beginPath();
  c.moveTo(x + r, y);
  c.arcTo(x + w, y, x + w, y + h, r);
  c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r);
  c.arcTo(x, y, x + w, y, r);
  c.closePath();
}

/* ---------------- UI update ---------------- */
function updateUI(hasFace, scores, detectionScore) {
  let dominantKey = 'neutral';
  let dominantVal = -1;

  EMOTIONS.forEach(e => {
    const pct = Math.round((scores[e.key] || 0) * 100);
    const fill = document.getElementById(`fill-${e.key}`);
    const val = document.getElementById(`val-${e.key}`);
    const row = document.getElementById(`row-${e.key}`);
    fill.style.width = `${pct}%`;
    val.textContent = `${pct}%`;
    row.classList.remove('dominant');
    if (scores[e.key] > dominantVal) { dominantVal = scores[e.key]; dominantKey = e.key; }
  });

  const dominantMeta = EMOTIONS.find(e => e.key === dominantKey);
  const dominantPct = Math.round(dominantVal * 100);

  if (hasFace) {
    document.getElementById(`row-${dominantKey}`).classList.add('dominant');
    els.dominantTag.textContent = `${dominantMeta.label} ${dominantMeta.glyph}  ${dominantPct}%`;
    els.dominantTag.style.color = dominantMeta.color;
  } else {
    els.dominantTag.textContent = '— NO SIGNAL —';
    els.dominantTag.style.color = 'var(--text-faint)';
  }

  const confPct = hasFace ? Math.round(detectionScore * 100) : 0;
  els.confidenceFill.style.width = `${confPct}%`;
  els.confidenceValue.textContent = `${confPct}%`;

  // stability = inverse of recent variance in dominant score
  stabilityHistory.push(dominantVal);
  if (stabilityHistory.length > 24) stabilityHistory.shift();
  const mean = stabilityHistory.reduce((a, b) => a + b, 0) / stabilityHistory.length;
  const variance = stabilityHistory.reduce((a, b) => a + (b - mean) ** 2, 0) / stabilityHistory.length;
  const stability = hasFace ? Math.max(0, Math.min(100, Math.round((1 - Math.min(variance * 8, 1)) * 100))) : 0;
  els.stabilityFill.style.width = `${stability}%`;

  return { dominantKey, dominantMeta, dominantPct };
}

/* ---------------- detection loop ---------------- */
async function detectLoop() {
  if (paused) { rafId = requestAnimationFrame(detectLoop); return; }

  const options = new faceapi.TinyFaceDetectorOptions({
    inputSize: DETECTOR_INPUT_SIZE,
    scoreThreshold: DETECTOR_SCORE_THRESHOLD,
  });

  try {
    const result = await faceapi
      .detectSingleFace(els.video, options)
      .withFaceLandmarks(true)
      .withFaceExpressions();

    if (result) {
      framesSinceFace = 0;
      const raw = result.expressions;
      EMOTIONS.forEach(e => {
        const target = raw[e.key] || 0;
        smoothedScores[e.key] = smoothedScores[e.key] + SMOOTHING_ALPHA * (target - smoothedScores[e.key]);
      });
      const { dominantMeta } = updateUI(true, smoothedScores, result.detection.score);
      drawHUD(result, dominantMeta.label, dominantMeta.color, Math.round(smoothedScores[dominantMeta.key] * 100));
    } else {
      framesSinceFace++;
      if (framesSinceFace >= LOST_SIGNAL_FRAMES) {
        EMOTIONS.forEach(e => { smoothedScores[e.key] *= 0.9; });
        updateUI(false, smoothedScores, 0);
        ctx.clearRect(0, 0, els.overlay.width, els.overlay.height);
      }
    }
  } catch (err) {
    // keep looping even if a single frame errors
    console.warn('detection frame error', err);
  }

  fpsFrames++;
  const now = performance.now();
  if (now - fpsLast >= 1000) {
    els.fpsChip.textContent = `${fpsFrames} fps`;
    fpsFrames = 0;
    fpsLast = now;
  }

  rafId = requestAnimationFrame(detectLoop);
}

/* ---------------- pause/resume ---------------- */
els.toggleCamBtn.addEventListener('click', () => {
  paused = !paused;
  els.toggleCamBtn.textContent = paused ? 'Resume' : 'Pause';
  els.scanSweep.style.animationPlayState = paused ? 'paused' : 'running';
  if (paused) {
    els.video.pause();
  } else {
    els.video.play();
  }
});

/* ---------------- boot ---------------- */
(async function boot() {
  try {
    await loadModels();
  } catch (err) {
    console.error(err);
    setModelStatus('error', 'model failed to load');
    setIdle('Could not load the ML model. Check your connection and reload.');
    return;
  }

  try {
    await startWebcam();
  } catch (err) {
    console.error(err);
    setIdle('Camera access denied. Allow camera permissions and reload the page.');
    return;
  }

  detectLoop();
})();

window.addEventListener('beforeunload', () => {
  if (stream) stream.getTracks().forEach(t => t.stop());
  if (rafId) cancelAnimationFrame(rafId);
});
