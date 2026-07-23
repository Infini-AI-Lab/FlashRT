# Adding a new application

An application is a pipeline that strings one or more supported models
(and, where useful, third-party engines like vLLM or vLLM-Omni) into an
interactive real-time loop. You write the smallest thing that can work,
a sequential single-GPU reference plus a frontend, and the optimization
agent derives the efficient deployments from it. Write the reference for
clarity, not speed: it is the specification the agent validates every
optimized variant against.

Any shipped application under `flashrt/apps/` is a complete worked example to
keep open while following this guide.

## 1. Copy the template

```bash
cp -r flashrt/apps/_template flashrt/apps/<app>
```

Then replace `flashrt.apps._template` with `flashrt.apps.<app>` in the
stub imports and rename the `App*` classes. The copied directory:

```
flashrt/apps/<app>/
├── README.md      ← short description of what the application does
├── config.yaml    ← runtime config
├── adapter.py     ← frontend ↔ backend IPC contract
├── reference/     ← your sequential reference backend
├── frontend/      ← your frontend
└── backend/       ← leave as seeded; the agent fills this
```

## 2. Fill in `config.yaml`

Model/checkpoint paths, generation settings, and the shared-memory buffer
names. Pick one fixed set of buffer names (`<app>_video`, `<app>_ctrl`,
...) and never vary them per backend. Every backend creates
buffers under these exact names and the frontend attaches to them by
name, which is what lets one frontend drive the reference backend and
every optimized variant without changes.

## 3. Define the adapter (`adapter.py`)

The adapter is the application's IPC contract and the only interface between a
frontend (or a test harness) and a backend. It attaches to the buffers
the backend creates: a control buffer for opcodes (1 = start,
2 = terminate, 3 = reset) plus one `SharedTensorBuffer` per input stream
(actions, audio, ...) and per output stream (frames, audio, ...), using
the primitives in `flashrt/channels/shm_channel/`. Keep it small; both
sides of the application depend on its stability.

## 4. Write the reference backend (`reference/`)

- `pipeline.py` — the models, executed strictly in sequence on one GPU.
  Reuse the shared runtime: model runners under `flashrt/runner/` (DiT,
  VAE, text encoders), model implementations under `flashrt/models/`,
  KV caches under `flashrt/memory/`. Stages served by an external engine
  (vLLM, vLLM-Omni) run as black boxes inside the pipeline.
- `worker.py` — owns the buffers (`create=True`), runs the control loop
  (start / terminate / reset opcodes), polls inputs, steps the pipeline,
  writes outputs. Include a warmup that drives dummy chunks through the
  pipeline so compilation happens before the first real input, and log a
  `<App> backend READY` line when done; the frontend flow documented in
  `docs/frontends.md` tells users to wait for it.
- `launch_backend.py` — loads `config.yaml` and starts the worker.

## 5. Write the frontend (`frontend/`)

Whatever surface fits the application: a self-hosted web page over WebRTC or a
LiveKit publisher (use `flashrt/frontend/livekit_utils.py`; see
`docs/frontends.md`); the shipped applications include examples of both.
The frontend must drive backends only through the adapter.

If the application needs checkpoints on disk, declare them in a
`flashrt/apps/<app>/weights.py` manifest (see the template's stub and
`flashrt/weights/components.py`): reuse shared components where they
apply and define application-specific ones locally. `python -m
flashrt.weights <app>` then handles download, reuse, and any conversion.
Models that load by HuggingFace repo id need no manifest entry.

## 6. Run the reference end-to-end

Backend first, wait for READY, then frontend. Until this works, the
agent has nothing to validate against.

## 7. Run the optimization agent

Point a coding agent at the repo root and name your application. The agent's
contract is `AGENTS.md` (repo root) plus `flashrt/apps/AGENTS.md`: it
converts the reference to IR, validates the IR by execution, derives
deployment variants from the IR analysis, and measures every variant for
correctness and performance, writing only under
`flashrt/apps/<app>/backend/`. A prompt in the shape that works:

> Following the provided AGENTS.md documentation, please optimize the
> `<app>` pipeline. This pipeline enables <what the user experiences>:
> <input> is sent through <models/stages> to produce <output>. You have
> up to N GPUs on this node. You may use `assets/<fixture>` as example
> input for your tests. Optimize for <latency / throughput / both>, and
> highlight which variant is optimal for each metric across GPU counts.
> Warm-up may occur on the first request, so measure from the second
> request onward.

The agent leaves behind optimized variants, their launch tooling, and
the IR conversion under `backend/`.

## 8. Publish the application

Create `examples/<app>/`: the per-GPU-budget backend scripts
(`run_<n>gpu[_<metric>].sh`, one per variant worth recommending) go under
a `<platform>/` subdirectory (`cuda` or `rocm`) matching the hardware
they target; the shared `run_reference.sh` and `run_frontend.sh` sit at
the `examples/<app>/` top level, alongside a README documenting setup
(weight download, credentials) and the run flow. Mirror an existing
application's examples directory. The application-side README stays a
description; everything about running lives here.
