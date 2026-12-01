"""Gemini AI Traffic Chatbot service using the official google-genai SDK."""

from __future__ import annotations

import logging
import os
import sys
from typing import Dict, List, Optional

from traffic_advisory import config as advisory_config

from .context_builder import format_context_for_prompt

logger = logging.getLogger(__name__)
if not logger.handlers and not logging.getLogger().handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

DEFAULT_CHATBOT_MODEL = "gemini-3.5-flash"

PREDEFINED_QUESTIONS = [
    "What is the current traffic condition?",
    "Which vehicle category has the highest count?",
    "When was the peak traffic interval?",
    "What actions are recommended to reduce congestion?",
]

SYSTEM_INSTRUCTION = """You are TrafficVision Assistant, a factual AI helper embedded inside the TrafficVision traffic monitoring dashboard.

STRICT RULES:
1. Answer ONLY using the supplied TRAFFICVISION DATA CONTEXT below.
2. NEVER invent vehicle counts, traffic conditions, peak intervals, timestamps, GPS locations, speeds, or forecasts.
3. Clearly distinguish:
   - Measured observations (counts, intervals, transitions, ROI zones)
   - Moving-average forecast estimates (note clearly that SARIMA is NOT implemented; only moving average is used if available)
   - Advisory recommendations (suggestions for human traffic authorities, not automatic signal commands)
4. If required data is missing or unavailable, explicitly state that data is insufficient or unavailable.
5. If the user asks about a topic unrelated to TrafficVision, traffic monitoring, or traffic management, politely explain that this chatbot is designed only for TrafficVision traffic-monitoring questions.
6. Keep responses clear, concise, and professional in plain English."""


def _redact_secret(text: str, secret: str) -> str:
    """Remove any accidental occurrence of the API key from logs or UI messages."""
    cleaned = str(text or "")
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _resolve_api_key() -> str:
    """Read GEMINI_API_KEY from environment/.env or Streamlit secrets without exposing it."""
    key = advisory_config.get_api_key()
    if key and key != "your_api_key_here":
        return key
    try:
        import streamlit as st
        sec_val = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if sec_val and sec_val != "your_api_key_here":
            return sec_val
    except Exception:
        pass
    return ""


def _resolve_model() -> str:
    model = advisory_config.get_model()
    if model:
        return model
    return os.getenv("GEMINI_MODEL", DEFAULT_CHATBOT_MODEL).strip() or DEFAULT_CHATBOT_MODEL


def _classify_api_error(code: Optional[int], status: Optional[str], safe_message: str) -> str:
    """Turn an APIError status code + safe message into a clear diagnosis."""
    code_str = f"HTTP {code}" if code is not None else "API error"
    status_str = f" ({status})" if status else ""
    lower_msg = safe_message.lower()

    if code in (401, 403):
        reason = "Authentication or permission error — verify GEMINI_API_KEY."
    elif code == 404:
        reason = "Model not found or unavailable for this API key — check GEMINI_MODEL."
    elif code == 429 or "quota" in lower_msg or "resource_exhausted" in lower_msg:
        reason = "API quota or rate limit exceeded — please retry shortly."
    elif code == 400:
        reason = "Invalid request or unsupported model/parameter."
    else:
        reason = "Gemini API request failed."

    detail = f" Details: {safe_message}" if safe_message else ""
    return f"Gemini API error [{code_str}{status_str}]: {reason}{detail}"


def ask_traffic_chatbot(
    question: str,
    context: Dict,
    history: Optional[List[Dict[str, str]]] = None,
    client=None,
) -> Dict:
    """Send a question + real TrafficVision context to Gemini and return a safe response dict."""
    cleaned_question = (question or "").strip()
    model_name = _resolve_model()

    if not cleaned_question:
        return {
            "ok": False,
            "answer": "Please enter a traffic-related question first.",
            "error": "Empty question.",
            "status_code": None,
            "model": model_name,
            "source": "validation",
        }

    if not context or not context.get("available"):
        return {
            "ok": False,
            "answer": (
                "No traffic monitoring data is available yet. Please upload and process a video "
                "or run Live Camera Monitoring in the Video Analysis tab first."
            ),
            "error": "No traffic data available.",
            "status_code": None,
            "model": model_name,
            "source": "no_data",
        }

    api_key = ""
    if client is None:
        api_key = _resolve_api_key()
        if not api_key:
            logger.warning("Gemini chatbot unavailable: GEMINI_API_KEY is not set.")
            return {
                "ok": False,
                "answer": (
                    "Gemini API key is not configured. Set `GEMINI_API_KEY` in your `.env` file "
                    "or environment variables to enable the AI chatbot. "
                    "The rule-based Traffic Advisory above remains fully functional."
                ),
                "error": "GEMINI_API_KEY is not set.",
                "status_code": None,
                "model": model_name,
                "source": "missing_key",
            }
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
        except ImportError:
            logger.error("Gemini chatbot failed: google-genai package is missing.")
            return {
                "ok": False,
                "answer": "The `google-genai` package is not installed. Run `pip install google-genai`.",
                "error": "google-genai SDK missing.",
                "status_code": None,
                "model": model_name,
                "source": "sdk_error",
            }
        except Exception as exc:
            safe_exc = _redact_secret(str(exc), api_key)
            logger.error("Gemini client initialization failed (%s): %s", type(exc).__name__, safe_exc)
            return {
                "ok": False,
                "answer": f"Could not initialize the Gemini client ({type(exc).__name__}): {safe_exc}",
                "error": f"Client init failed ({type(exc).__name__}).",
                "status_code": None,
                "model": model_name,
                "source": "client_error",
            }

    context_block = format_context_for_prompt(context)
    history_lines: List[str] = []
    for turn in (history or [])[-6:]:
        role = turn.get("role", "user").upper()
        content = (turn.get("content") or "").strip()
        if content:
            history_lines.append(f"{role}: {content}")

    prompt_parts = [
        "=== TRAFFICVISION DATA CONTEXT ===",
        context_block,
    ]
    if history_lines:
        prompt_parts += ["", "=== RECENT CONVERSATION ===", *history_lines]
    prompt_parts += ["", "=== USER QUESTION ===", cleaned_question]
    full_prompt = "\n".join(prompt_parts)

    try:
        from google.genai import errors as genai_errors
        from google.genai import types
        api_error_cls = genai_errors.APIError
    except ImportError:
        api_error_cls = ()  # Allows mocked client tests even if SDK is absent
        types = None

    try:
        gen_config = (
            types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, temperature=0.2)
            if types is not None
            else None
        )
        response = client.models.generate_content(
            model=model_name,
            contents=full_prompt,
            config=gen_config,
        )
    except api_error_cls as exc:
        code = getattr(exc, "code", None)
        api_status = getattr(exc, "status", None)
        raw_msg = getattr(exc, "message", None) or str(exc)
        safe_msg = _redact_secret(raw_msg, api_key)
        logger.error(
            "Gemini APIError | model=%s | code=%s | status=%s | message=%s",
            model_name,
            code,
            api_status,
            safe_msg,
        )
        friendly = _classify_api_error(code, api_status, safe_msg)
        return {
            "ok": False,
            "answer": friendly,
            "error": f"HTTP {code} ({api_status}): {safe_msg}",
            "status_code": code,
            "api_status": api_status,
            "model": model_name,
            "source": "api_error",
        }
    except Exception as exc:
        safe_msg = _redact_secret(str(exc), api_key)
        logger.error(
            "Gemini unexpected error | model=%s | type=%s | message=%s",
            model_name,
            type(exc).__name__,
            safe_msg,
        )
        return {
            "ok": False,
            "answer": f"Gemini request failed ({type(exc).__name__}): {safe_msg}",
            "error": f"{type(exc).__name__}: {safe_msg}",
            "status_code": None,
            "model": model_name,
            "source": "api_error",
        }

    answer_text = (getattr(response, "text", None) or "").strip()
    if not answer_text:
        logger.warning("Gemini returned an empty response for model=%s.", model_name)
        return {
            "ok": False,
            "answer": "Gemini returned an empty response. Please try asking again.",
            "error": "Empty response.",
            "status_code": None,
            "model": model_name,
            "source": "empty_response",
        }

    return {
        "ok": True,
        "answer": answer_text,
        "error": None,
        "status_code": 200,
        "model": model_name,
        "source": "gemini",
    }
