"""Caption generation through Vertex AI (Gemini on Google Cloud).

Case Study 4 extra credit. Hugging Face ended free inference credits, so the
remote path moved to Vertex AI. Same signature and same prompt as remote_llm,
and every failure raises VertexCaptionError, a RemoteCaptionError subclass, so
the router still has exactly one exception type to catch.

Credentials: GCP_SA_KEY_B64 (a base64 service account key) on Azure and AWS;
otherwise Application Default Credentials (Cloud Run's service account, or
`gcloud auth application-default login` on a laptop).
"""

import base64
import json
import os

from .parsing import CaptionParseError, parse_caption_payload
from .remote_llm import RemoteCaptionError
from .styles import build_messages

DEFAULT_MODEL = os.environ.get("VERTEX_MODEL", "gemini-3.8-flash")
MAX_OUTPUT_TOKENS = 2048
_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
_CLIENT = None


class VertexCaptionError(RemoteCaptionError):
    """Raised for any failure of the Vertex AI path."""


def _get_client():  # pragma: no cover - needs google-genai and real credentials
    """Build the Vertex AI client once per process and cache it."""
    global _CLIENT
    if _CLIENT is None:
        import google.auth
        from google import genai
        from google.oauth2 import service_account

        key_b64 = os.environ.get("GCP_SA_KEY_B64")
        if key_b64:
            info = json.loads(base64.b64decode(key_b64))
            creds = service_account.Credentials.from_service_account_info(
                info, scopes=_SCOPES
            )
            project = info["project_id"]
        else:
            creds, project = google.auth.default(scopes=_SCOPES)
        _CLIENT = genai.Client(
            vertexai=True,
            project=os.environ.get("GOOGLE_CLOUD_PROJECT", project),
            location="global",
            credentials=creds,
        )
    return _CLIENT


def generate_captions(
    scene: str,
    style: str,
    n: int = 3,
    temperature: float = 0.9,
    topic: str = "",
    model: str = DEFAULT_MODEL,
    token: str | None = None,
) -> list[str]:
    """Return up to ``n`` captions from Gemini. ``token`` is unused (HF only)."""
    system, user = (m["content"] for m in build_messages(scene, style, n, topic))
    config = {
        "system_instruction": system,
        "temperature": temperature,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "response_mime_type": "application/json",
        # Captions need little reasoning; without a cap, thinking can use the
        # whole budget and leave an empty answer.
        "thinking_config": {"thinking_level": "LOW"},
    }
    try:
        response = _get_client().models.generate_content(
            model=model, contents=user, config=config
        )
    except Exception as exc:
        raise VertexCaptionError(f"{type(exc).__name__}: {exc}") from exc

    try:
        return parse_caption_payload(response.text or "", n, allow_lines=False)
    except CaptionParseError as exc:
        candidates = getattr(response, "candidates", None) or []
        finish = "unknown"
        if candidates:
            finish = getattr(candidates[0], "finish_reason", "unknown")
        raise VertexCaptionError(f"{exc} (finish_reason={finish})") from exc