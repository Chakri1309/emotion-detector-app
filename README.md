# AFFECT — Real-Time Facial Emotion Scanner

A browser-based, on-device facial emotion recognition app. No Python, no backend,
no frames ever leave the device — detection and expression recognition run
entirely client-side via TensorFlow.js. This is what makes it deployable on
Vercel: your original OpenCV/Python version needs a persistent local webcam
process, which serverless hosts like Vercel can't run. This version accesses
the webcam directly in the visitor's browser instead.

## What's inside

- `index.html` — page structure
- `style.css` — dark instrument-panel UI, animated bars, scanning reticle
- `script.js` — model loading, webcam capture, detection loop, smoothing
- `vercel.json`, `package.json` — deploy config

Detection uses `@vladmandic/face-api` (an actively maintained face-api.js fork)
with:
- **TinyFaceDetector** for face localization
- **68-point tiny landmark model** for alignment
- **Face expression model** for the 7 emotion scores (angry, disgusted,
  fearful, happy, neutral, sad, surprised)

## Accuracy notes (read this)

The pretrained expression model is the same class of model your Python app
used — it's a general-purpose model, not trained on you specifically. To make
it feel more accurate and stable than the raw per-frame output:

- **Temporal smoothing**: each emotion score is exponentially smoothed across
  frames (`SMOOTHING_ALPHA` in `script.js`), so it no longer flickers between
  labels every frame like typical demos.
- **Higher input resolution**: the detector runs at 320px input size (vs the
  128px many tutorials default to) for better accuracy at a small speed cost.
- **Confidence + stability meters**: shown explicitly so low-confidence frames
  are visible rather than hidden.

If you want meaningfully higher accuracy than any pretrained model can give
(e.g. tuned to your own face, lighting, or a specific use case), the real fix
is fine-tuning on your own labeled data — that's a separate, bigger project
(usually still done in Python/PyTorch, then exported to TensorFlow.js). Happy
to help with that separately if you want it.

Tuning knobs, all in `script.js`:
```js
const SMOOTHING_ALPHA = 0.28;        // lower = smoother but slower to react
const DETECTOR_INPUT_SIZE = 320;     // higher = more accurate, slower
const DETECTOR_SCORE_THRESHOLD = 0.5;
```

## Run it locally

You need a local static server — opening `index.html` directly with
`file://` will block camera access in most browsers.

**Option A — Node (recommended, works on Windows/Mac/Linux):**
```bash
npx serve .
```
Then open the printed URL (usually `http://localhost:3000`).

**Option B — Python:**
```bash
python -m http.server 3000
```
Then open `http://localhost:3000`.

**Option C — VS Code:** install the "Live Server" extension, right-click
`index.html` → "Open with Live Server".

Your browser will prompt for camera permission — allow it. localhost is
treated as a secure origin, so the camera works there without HTTPS.

## Deploy to Vercel

**Fastest — Vercel CLI:**
```bash
npm i -g vercel
cd affect-emotion-scanner
vercel
```
Follow the prompts (link/create a project). It will detect this as a static
site automatically — no build step needed. Run `vercel --prod` to push to
production.

**Or — GitHub import (no CLI):**
1. Push this folder to a new GitHub repo.
2. Go to vercel.com → **Add New… → Project** → import that repo.
3. Framework preset: **Other** (static). Leave build command empty, output
   directory as `.` / root.
4. Deploy.

Once deployed, camera access works because Vercel serves over HTTPS
automatically (browsers require a secure origin for `getUserMedia`, and
HTTPS satisfies that everywhere, not just localhost).

## Browser support

Needs a modern browser with WebGL (for TensorFlow.js) and `getUserMedia`
(Chrome, Edge, Firefox, Safari 15+). Mobile browsers work too, though older
phones will see lower FPS.
