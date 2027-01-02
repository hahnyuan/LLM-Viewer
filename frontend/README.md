[LLM Viewer](../README.md) / Local setup

# Run the viewer locally

Use Python 3.11+ for the API and Node.js 20+ for the development server. Open two terminals at the repository root. The frontend has no npm dependencies.

**Terminal 1 · API**

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r deploy/requirements.txt
LLM_VIEWER_OFFLINE=1 python3 viewer_api.py
```

**Terminal 2 · Web client**

```sh
cd frontend
npm run dev
```

Open [127.0.0.1:5173](http://127.0.0.1:5173/). The development server forwards `/api/catalog`, `/api/analyze` and `/api/sweep` to `http://127.0.0.1:5050`. Refresh the page after editing. To change ports, run `LLM_VIEWER_OFFLINE=1 python3 viewer_api.py --port 5051` and `PORT=5174 API_ORIGIN=http://127.0.0.1:5051 npm run dev`.

## HTTP API

Run these requests against the Python server. The second request reproduces the [4-bit example](../README.md#cli).

```sh
curl -fsS http://127.0.0.1:5050/api/catalog

curl -fsS http://127.0.0.1:5050/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B",
    "hardware": "nvidia_RTX5090",
    "prompt": 16384,
    "output": 2048,
    "w_bits": 4,
    "compute_efficiency": 0.60,
    "bandwidth_efficiency": 0.75,
    "kernel_launch_us": 1
  }'
```

Read `summary` for request totals, `layers` for operator costs and `warnings` for estimates that need a closer look. The browser sends its own defaults. A request with only a model ID uses the [engine defaults](../inference.py): H100 SXM, 2,048 input tokens, 128 output tokens, 16-bit weights and both efficiencies set to 1.

For a Chat request, `summary.prefill_throughput` counts input tokens per second. `decode_throughput` counts output tokens per second after the first token. The existing `throughput` field covers the full request in Chat and just the selected phase in Prefill or Decode. All three rates include every sequence across the batch and DP replicas.

Use `prefill_latency` and `decode_latency` for time spent in each phase, in seconds. Their sum equals `latency`. A skipped phase has zero duration and a `null` rate (blank in the browser CSV). For example, Chat with `output: 1` has `decode_steps: 0`. The older `ttft` and `tpot` fields still estimate the first token and a single decode step even when a phase is skipped.

`kernel_launches` counts local operator calls. `kernel_launch_time` gives their total launch overhead in seconds, already included in `latency`. Set `kernel_launch_us` to 0 to exclude that overhead.

For a parameter sweep, send an array of 1–16 analysis requests to `POST /api/sweep`. The response contains one report per input in the same order.

## Build and test

| Command in `frontend/` | What it does |
| --- | --- |
| `node --test *.test.js` | Check graph layout, execution order, memory suggestions and report caching. |
| `node tools.js docs` | Regenerate the [parameter reference](../docs/reference.md) after editing [the glossary](src/reference.js). |
| `npm run build` | Replace `dist/` with the HTML, JavaScript, CSS and SVG assets. |
| `npm run preview` | Serve the last build with the same API proxy as `npm run dev`. |

In production, serve `dist/` and proxy `/api/` on the same origin. The [Nginx configuration](../deploy/llm-viewer.conf) shows how the public site routes requests to [Gunicorn](../deploy/llm-viewer.service).

**Share** puts the current settings, including custom device specs, in the URL. Anyone with the link can read those settings. Saved comparisons stay in the page until you reload.
