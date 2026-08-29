# SenseiSnipe

A web app to analyze hockey shots and sport poses. Pose estimation runs
**entirely in the browser** with Google's MediaPipe Pose Landmarker — no
backend, no server-side processing, nothing uploaded anywhere.

**Live:** https://feliciakatzman.github.io/SenseiSnipe/

## Structure

```
SenseiSnipe/
├── index.html
├── styles.css
├── app.js                 MediaPipe detection + metric math
├── models/
│   └── pose_landmarker_full.task   (~9 MB, self-hosted model)
└── README.md
```

## Run locally

It's a static site, but it must be served over HTTP (ES modules + the model
file won't load from `file://`):

```bash
python -m http.server 5500
```

Then visit http://localhost:5500

> The Python here is *only* a static file server for convenience — there is no
> Python application. Any static server works (e.g. `npx serve`).

## How it works

- The MediaPipe **WASM runtime** loads from a CDN; the **model** (`.task`) is
  self-hosted in `models/`, so the app has no hard dependency on a Google URL
  at analysis time.
- Upload an image or video. For video, the whole clip is analyzed up front
  (progress bar), then a pose skeleton is replayed perfectly synced to playback.
- **Run analysis** computes mechanics from the 33 body landmarks and grades them
  against target ranges, with tips and an overall score:
  - **Weight transfer** — hip-centre travel across the clip
  - **Leg loading** — deepest knee bend
  - **Stance width** — ankle spread relative to shoulder width
  - **Hip–shoulder rotation** — torso twist
  - **Follow-through** — extension of the raised arm
  - **Wrist snap speed** — peak wrist velocity at release (the release window is
    re-sampled at fine time steps for a truer read of the fast snap)
  - **Kinetic sequence** — do the hips lead the hands?
- The **camera angle is auto-detected** from 3D shoulder geometry (side-on vs
  front-on) and can be overridden manually. Metrics are only scored when the
  view supports them, keeping the numbers honest.

> The target ranges live in the `METRICS` array at the top of `app.js` — tune
> them for your sport and angle.

## Deploy

Fully static — host on any static host with HTTPS (GitHub Pages, Netlify,
Cloudflare Pages, Vercel, Firebase). HTTPS is required for MediaPipe to run.
This repo is deployed via GitHub Pages from the repo root.
