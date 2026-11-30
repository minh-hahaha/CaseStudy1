"""Routing and failover between the remote and local caption models.

This module *is* Deliverable 6. All failover logic lives here and nowhere else,
so the behaviour has exactly one place to be read, tested, and demonstrated.
"""
import os
import time

from . import local_llm, metrics, remote_llm, vertex_llm

AUTO_MODE = "Auto (remote, fail over to local)"
REMOTE_ONLY_MODE = "Remote only"
LOCAL_ONLY_MODE = "Local only (no API calls)"
MODES = [AUTO_MODE, REMOTE_ONLY_MODE, LOCAL_ONLY_MODE]

REMOTE_LABEL = f"Remote API path: BLIP + {remote_llm.DEFAULT_MODEL}"
LOCAL_LABEL = f"Local path: BLIP + {local_llm.MODEL_ID}"
VERTEX_LABEL = f"Remote API path: BLIP + Vertex AI {vertex_llm.DEFAULT_MODEL}"


def _remote_provider():
    """Pick the remote LLM host: REMOTE_PROVIDER=vertex, else Hugging Face."""
    if os.environ.get("REMOTE_PROVIDER", "hf").lower() == "vertex":
        return vertex_llm, VERTEX_LABEL
    return remote_llm, REMOTE_LABEL

def _result(captions, source, start, note=""):
    """Shape every return value identically so the UI has one contract."""
    return {
        "captions": captions,
        "source": source,
        "elapsed": time.perf_counter() - start,
        "note": note,
    }


def _serve_locally(scene, style, n, temperature, topic, start, note):
    """Run the local path, reporting a readable note if it also fails."""
    print("[MODE] local")
    attempt = time.perf_counter()
    try:
        captions = local_llm.generate_captions(scene, style, n, temperature, topic)
    except local_llm.LocalCaptionError as exc:
        metrics.observe_caption("local", "error", time.perf_counter() - attempt, 0)
        reasons = [note, f"Local path also failed: {exc}"]
        return _result([], LOCAL_LABEL, start, " — ".join(r for r in reasons if r))
    metrics.observe_caption("local", "ok", time.perf_counter() - attempt, len(captions))
    return _result(captions, LOCAL_LABEL, start, note)

def make_captions(
    scene: str,
    style: str,
    n: int = 3,
    temperature: float = 0.9,
    topic: str = "",
    mode: str = AUTO_MODE,
    token: str | None = None,
) -> dict:
    """Produce captions and report which model actually served the request.

    Returns a dict with keys ``captions``, ``source``, ``elapsed`` and ``note``.
    The ``source`` value satisfies Deliverable 6c: the caller can always state
    which model handled the request.
    """
    start = time.perf_counter()

    if mode == LOCAL_ONLY_MODE:
        return _serve_locally(
            scene, style, n, temperature, topic, start,
            "Local-only mode selected. No API call was made.",
        )

    provider, remote_label = _remote_provider()
    attempt = time.perf_counter()
    try:
        print(f"[MODE] api ({provider.__name__})")
        captions = provider.generate_captions(
            scene, style, n, temperature, topic=topic, token=token
        )
        elapsed = time.perf_counter() - attempt
        metrics.observe_caption("remote", "ok", elapsed, len(captions))
        return _result(captions, remote_label, start)
    except remote_llm.RemoteCaptionError as exc:
        metrics.observe_caption("remote", "error", time.perf_counter() - attempt, 0)
        if mode == REMOTE_ONLY_MODE:
            return _result(
                [], remote_label, start,
                f"Remote call failed and failover is disabled. {exc}",
            )
        metrics.FAILOVERS.inc()
        return _serve_locally(
            scene, style, n, temperature, topic, start,
            f"Remote path failed, served locally instead. Reason: {exc}",
        )