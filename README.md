# Hockey Poser

A web app to analyze hockey shots and sport poses. Pose estimation runs
**entirely in the browser** with Google's MediaPipe Pose Landmarker — no
backend, no server-side processing, nothing uploaded anywhere.

## Structure

```
Hockey Poser/
├── frontend/
│   ├── index.html
│   ├── styles.css
│   ├── app.js                 MediaPipe detection + metric math
│   └── models/
│       └── pose_landmarker_full.task   (~9 MB, self-hosted model)
└── README.md
```

## Run locally

It's a static site, but it must be served over HTTP (ES modules + the model
file won't load from `file://`):

```bash
cd frontend
python -m http.server 5500
```

Then visit http://localhost:5500

> The Python here is *only* a static file server for convenience — there is no
> Python application. Any static server works (e.g. `npx serve`).

## How it works

- The MediaPipe **WASM runtime** loads from a CDN; the **model** (`.task`) is
  self-hosted in `frontend/models/`, so the app has no hard dependency on a
  Google URL at analysis time.
- Upload an image or video. The pose skeleton is drawn live on the preview
  (video overlays update during playback).
- **Run analysis** computes mechanics from the 33 body landmarks:
  - **Stance width** — ankle spread relative to shoulder width
  - **Knee flex** — hip–knee–ankle angle (deepest bend for video)
  - **Hip rotation** — torso twist between shoulder and hip lines
  - **Follow-through** — extension of the raised arm
  - **Overall form score** — weighted 0–100 composite
- Videos are sampled across the clip and aggregated (deepest knee bend, widest
  base, max rotation, fullest follow-through).

> The scoring thresholds in `app.js` (`scoreFrom`) are heuristic starting
> points — tune them for your sport and angle.

## Deploy

Because it's fully static, host the `frontend/` folder on any static host with
HTTPS: GitHub Pages, Netlify, Cloudflare Pages, Vercel, or Firebase Hosting.
HTTPS is required for MediaPipe to run.
