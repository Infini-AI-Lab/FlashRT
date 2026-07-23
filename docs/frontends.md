# Running the frontends

Every application runs as two processes: a backend (the model pipeline)
and a frontend (the page you interact with). Start a backend first, wait
for the `<App> backend READY` line in its log, then start the frontend
with `examples/<app>/run_frontend.sh`. The first backend launch takes
longer because kernels compile; later launches reuse the caches.

The frontend works with whichever backend variant is running, since all
variants of an application use the same shared-memory interface. Run one
backend per application at a time.

## Self-hosted web frontends

Some applications serve their own web page. `run_frontend.sh` starts a
local server on `http://localhost:8080` (set `FLASHRT_HOST` and
`FLASHRT_PORT` to change this) and the browser connects to it over
WebRTC. If the machine is remote, forward the port through SSH or your
IDE.

## LiveKit frontends

The other applications stream audio and video through LiveKit, a hosted
WebRTC service, and you join from your browser. One-time setup:

1. Create a free account at https://cloud.livekit.io and make a new
   project.
2. Create an API key for the project. The dialog shows three values:
   the project URL, the key, and the secret.
3. Copy `.env.example` to `.env` at the repo root and fill in those
   three values.

After that, `run_frontend.sh` prints a join URL when it starts. Open it
in a browser, allow the microphone or webcam when asked, and interact.
