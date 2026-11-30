# DS/CS553 Case Study 3: Docker, Monitoring and Public Access

## a. Group Members' Names

Minh Ha, Maxwell Jeronimo (group 7)

## b. Docker Setup Process

**VM access and ports.** Case Study 3 moved every group onto one shared VM (`class-docker`, 16 CPUs, 64 GB RAM), reached through `melnibone.wpi.edu` on SSH port 2222. Each teammate logs in with their own key. Our group claimed host ports 4700-4709 in the class Google Sheet.

**One image, two products.** In Case Study 1 both products lived in one Gradio app, with a Routing control choosing the caption path. Rather than maintain two codebases, we built one image and chose the product at run time with the `MEME_PRODUCT` environment variable, read once at startup in `app.py`:

| `MEME_PRODUCT` | Routing options shown | Calls the remote API | Needs `HF_TOKEN` |
|---|---|---|---|
| `api` | Auto (remote, fail over to local), Remote only | Yes | Yes |
| `local` | Local only (BLIP + Qwen3-0.6B) | No | No |
| `both` (default) | All three, plus the Model Lab tab, as on the Hugging Face Space | Yes | Yes |

The page heading shows which product a container is serving, and the side-by-side Model Lab tab only appears in `both`. An unknown value stops the app at startup with a clear error instead of silently serving the wrong product.

**The Dockerfile** orders layers from least to most frequently changed, so a code edit rebuilds in seconds:

1. Starts from `python:3.12-slim` and installs the `prometheus-node-exporter` apt package (Deliverable 2a).
2. Installs CPU-only PyTorch from the PyTorch CPU wheel index. It is the largest dependency and changes least often, and plain `torch` would pull gigabytes of CUDA libraries the VM cannot use.
3. Copies only `requirements-docker.txt` and installs it (`gradio[oauth]`, `transformers`, `pillow`, `huggingface_hub`, `httpx2`, `prometheus-client`). Copying the requirements file alone keeps this layer cached when app code changes.
4. Copies `app.py`, `src/` and `docker/entrypoint.sh` last.
5. Sets defaults (`GRADIO_SERVER_NAME=0.0.0.0`, `GRADIO_SERVER_PORT=7860`, `HF_HOME=/opt/hf-cache`, `MEME_PRODUCT=both`), exposes 7860, 8000 and 9100, and runs `entrypoint.sh`.

A `.dockerignore` keeps `.git`, `.venv`, tests, documentation, PDFs and any `.env` files out of the build context, so the context stays small and secrets cannot be baked into the image.

**Modifications for the container environment.**

- *Network binding.* Gradio listens on `127.0.0.1` by default, which is unreachable from outside a container. The `GRADIO_SERVER_NAME=0.0.0.0` and `GRADIO_SERVER_PORT` variables fix this without changing the launch code.
- *No GPU.* `spaces` (ZeroGPU) and `accelerate` only matter on Hugging Face, so they are left out of `requirements-docker.txt`. Without `spaces`, `src/compute.py` turns the `@gpu` decorator into a pass-through and selects the CPU, so the same code runs on the Space and in Docker.
- *Authentication.* There is no `SPACE_ID` in a container, so the OAuth login button is hidden and the remote path falls back to the `HF_TOKEN` environment variable. Only the API container receives the token.
- *Model cache.* `HF_HOME=/opt/hf-cache` is mounted as a shared named volume (`group7_hf_cache`), so BLIP and Qwen3-0.6B download once and survive rebuilds and restarts.

**Running the containers.** Both containers run from `group7/meme-creator-cs3:v3` with `--restart unless-stopped`, with VM ports bound to `127.0.0.1` so other groups cannot reach them directly:

| Container | `MEME_PRODUCT` | App (7860) | Metrics (8000) | Node exporter (9100) | IP on `group7_net` |
|---|---|---|---|---|---|
| `group7_api` | `api` | VM 4700 | VM 4704 | VM 4705 | 172.31.0.2 |
| `group7_local` | `local` | VM 4701 | VM 4706 | VM 4707 | 172.31.0.3 |

The token is entered at a hidden prompt, so it never lands in the repo, the image or shell history. The full stack is reproducible with `./deploy.sh`. Both products behave as on the Space: during our test traffic the API product handled 13 generate requests and the local product 7, all of which returned captions (Appendix).

## c. Monitoring Process

**Node exporter (Deliverable 2a).** The `prometheus-node-exporter` apt package is installed in the image (step 1 above), with `--no-install-recommends` and the apt lists removed to keep the layer small. A container runs one main process, so we replaced the old `CMD ["python", "app.py"]` with a small entrypoint script, `docker/entrypoint.sh`:

```sh
prometheus-node-exporter --web.listen-address=":9100" &
exec python /opt/app/app.py
```

The exporter runs in the background on its standard port, 9100. `exec` replaces the shell with Python, so `docker stop` signals the app directly. We confirmed both exporters with `curl localhost:4705/metrics` and `curl localhost:4707/metrics` on the VM.

**Python metrics with `prometheus_client` (Deliverable 2b).** We added `prometheus-client` to the requirements and put every metric definition in one module, `src/metrics.py`. When `app.py` starts, it calls `start_http_server(8000)` before `demo.launch()`, so the metrics are served on their standard port, 8000, separately from Gradio on 7860. The app exports eight metrics:

| Metric | Type | What it tells us |
|---|---|---|
| `meme_requests_total{action, status}` | Counter | Button clicks by action (generate, reroll, render, style_gallery) and outcome |
| `meme_inflight_requests` | Gauge | Requests being processed right now |
| `meme_vision_seconds` | Histogram | Time for local BLIP to describe an image |
| `meme_caption_seconds{path, outcome}` | Histogram | Caption time on the remote or local path, success or error |
| `meme_caption_source_total{path}` | Counter | Which path actually produced the captions |
| `meme_failovers_total` | Counter | Remote failures served by the local model instead |
| `meme_captions_returned_total` | Counter | Captions handed back to users |
| `meme_image_megapixels` | Histogram | Size of uploaded images, which drives BLIP time and memory |

The metrics are recorded in three places:

- A `@metrics.track(action)` decorator wraps each Gradio handler. It counts the request as `ok`, `failed` (the handler returned but the user got nothing, such as no captions) or `error` (it raised), and keeps the in-flight gauge accurate either way. It uses `functools.wraps`, because Gradio reads the handler's signature to inject the OAuth token.
- `app.py` records the image size and BLIP time for every description.
- `src/router.py` times each caption attempt by path and outcome, and records which path served the request. A failover is counted only when Auto mode recovers on the local model, not when Remote only fails.

`tests/test_metrics.py` covers the decorator outcomes, failover counting and image sizing with the models mocked, and all 7 tests pass.

**Prometheus and Grafana.** A Prometheus container on `group7_net` scrapes all four endpoints every 15 s by container name (`group7_api:8000`, `group7_api:9100`, and the same on `group7_local`). All four targets are UP. Grafana uses Prometheus as its data source and shows a nine-panel dashboard (traffic, errors, latency, failovers, CPU, memory) with anonymous read-only viewing: https://comfortable-guns-graphic-cook.trycloudflare.com/d/group7-meme

![Grafana dashboard during test traffic](cs3_images/grafana_dashboard.png)

*Grafana dashboard during test traffic (11/10/2026). Every caption was served by the local path, and the failover counter climbed with each API request.*

## d. Expose the Product

- API product (ngrok): https://jersey-herbs-elf.ngrok-free.dev
- Local product (Cloudflare): https://frontier-gbp-foundations-keywords.trycloudflare.com

ngrok worked immediately for the API product. A second ngrok tunnel for the local product, however, returned the same URL: the free plan gives one domain per account, and the second tunnel joined it, splitting visitors between the two products. We kept ngrok for the API product only.

For the local product and Grafana we used Cloudflare quick tunnels, which need no account. They first served Cloudflare error 1033, and the logs showed every QUIC connection timing out: the VM's network blocks QUIC (UDP). Adding `--protocol http2` fixed it. We then ran all three tunnels as Docker containers with `--restart unless-stopped`, so they no longer depend on an open SSH session.

## e. Additional Insights, Challenges, and Future Improvements

- **Shared-VM metrics.** The node exporter in a container reports the whole VM, so both containers show the same CPU and memory (about 43-47 GB in use across all groups). Per-container numbers need a tool like cAdvisor.
- **External quotas.** The remote path began returning `402 Payment Required` once the Hugging Face account used its free credits. Auto mode failed over to the local model, and `meme_failovers_total` made this visible. During our test traffic, all 14 remote attempts failed and were served locally.
- **Slow first start.** Grafana's first launch ran 819 database migrations, taking about fifteen minutes on the shared disk.

Future improvements: Docker Compose with Grafana provisioned from files, Alertmanager alerts on failover rate and latency, stable tunnel URLs (named Cloudflare tunnel or paid ngrok), and cAdvisor for per-container resources.

## f. [LLM] Analysis of Monitoring Data

After generating traffic on both public URLs, we exported every `meme_*` metric from both apps and the key `node_*` metrics from both node exporters (Appendix) and gave them to Claude Opus 5.5 (Anthropic).

**Prompt:**

> You are an MLOps engineer. Below are Prometheus metrics from two Docker containers running our meme-captioning app on a shared 16-CPU, 64 GB VM. The API product calls a remote LLM through Hugging Face and fails over to a local Qwen3-0.6B model; the local product only uses local models. Both containers run node_exporter. Analyze product health (traffic, errors, latency, failovers) and system health, identify the most important problems, and recommend concrete actions, in under 250 words.
>
> [metrics export, Appendix]

**Response:**

> 1. **The remote path is down.** All 14 remote caption attempts on the API product failed (mean 0.15 s each) and all 14 were served by the local model (`meme_failovers_total` = 14). Users still got captions, but the "API product" is effectively running locally. Restore the Hugging Face credentials or credits, and alert when the failover rate exceeds about 20%.
> 2. **Local captioning is slow with a long tail.** Mean caption time is 27 s (API container) and 29 s (local container). About half of requests finish within 8 s, but several take 32-128 s. Limit generated tokens, warm the model at startup, and consider fewer candidate captions (currently about 3 per request).
> 3. **Cold starts and oversized inputs.** Each container has one BLIP call over 16 s, likely the first request loading weights. Two API uploads were over 16 megapixels. Pre-load models at startup and downscale images before BLIP.
> 4. **Failed renders.** 3 of 13 renders on the API product failed. Check whether these are user errors (rendering with no caption selected) or bugs.
> 5. **System.** Memory is 75% used VM-wide (47 of 63 GB) and 5-minute load is 11.2 on 16 CPUs, with identical values from both exporters: these describe the shared VM, not our containers. No action is needed at this load, but add per-container metrics (cAdvisor) and memory limits before scaling.

## g. [Human] Action Decision

The analysis matches what we saw on the dashboard. We act on the cheap fixes with clear evidence and decline the ones that cost money or that the data does not support.

**Accept:**

- **Alert on failover rate.** The remote path failed 14 of 14 times, and we only noticed by reading the app's status text. An alert on `rate(meme_failovers_total[5m])` would have flagged it immediately.
- **Pre-load models and downscale images.** The single >16 s BLIP call in each container lines up with the first request after startup, and two uploads were over 16 megapixels (58 MP across 13 API images, against 6.5 MP across 7 local images). Warming the models in the entrypoint and resizing images before BLIP are small code changes.

**Reject or defer:**

- **Paying to restore the remote path.** Failover worked exactly as designed: every request still returned captions, and each failed remote call cost only 0.15 s. For a class project we accept local serving and document the cause (exhausted free Hugging Face credits) rather than paying for credits.
- **Optimizing local generation now.** A 27-29 s mean with a long tail is slow, but about half the requests finish within 8 s, and the tail likely includes CPU contention from other groups on the shared VM (5-minute load 11.2). Tuning tokens or quantizing is worth doing, but after we can measure per-container CPU.
- **Memory limits.** The 75% memory figure is VM-wide (both exporters report the same 47 GB), so it cannot be attributed to us. We will add cAdvisor first and set limits from real per-container numbers.

**Investigate:** the 3 failed renders. `burn_caption` returns nothing when no caption is selected, so these are most likely user clicks before choosing a caption; if so, we will disable the button until a caption is picked.

## Appendix: Metric Export for Section f

Collected from the VM with `curl localhost:<port>/metrics` after test traffic on both public URLs (11/10/2026). Histogram buckets are cumulative. Redundant histogram buckets (leading zeros and repeated counts) are omitted for length.

![Metric export, part 1](cs3_images/metrics_export_1.png)

![Metric export, part 2](cs3_images/metrics_export_2.png)
