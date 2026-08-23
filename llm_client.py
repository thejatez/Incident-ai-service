import json
import logging
import os
from typing import Any, Dict, List, Optional

import httpx

try:
    from google import genai
except ImportError:
    genai = None

from models import SimilarIncident

logger = logging.getLogger(__name__)

VALID_SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def _fallback_response(title: str, description: str, similar_incidents: Optional[List[SimilarIncident]] = None) -> Dict[str, Any]:
    summary = (
        f"{title}: review required; could not reach the configured LLM."
        if title
        else "New incident requires manual review because the configured LLM could not be reached."
    )
    response: Dict[str, Any] = {
        "severity": "MEDIUM",
        "summary": summary,
    }
    if similar_incidents is not None:
        response["similar_incidents"] = [
            {
                "title": item.title,
                "resolution_summary": item.resolution_summary,
                "similarity_score": round(float(item.similarity_score), 2),
            }
            for item in similar_incidents
        ]
    return response


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise ValueError("LLM returned empty content")

    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            payload = json.loads(candidate)
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Unable to parse structured JSON from model output: {text[:300]}")


def _build_prompt(title: str, description: str, similar_incidents: Optional[List[SimilarIncident]] = None) -> str:
    incident_context = f"Title: {title}\nDescription: {description}"
    if similar_incidents:
        examples = "\n".join(
            f"- {item.title}: {item.resolution_summary} (similarity={item.similarity_score:.2f})"
            for item in similar_incidents
        )
        incident_context += f"\n\nSimilar historical incidents:\n{examples}\nUse these as contextual hints but prioritize the current incident."

    return f"""
You are a triage assistant for an incident management system.
Classify the incident severity as exactly one of: LOW, MEDIUM, HIGH, CRITICAL.
Write a one-sentence summary of the incident in plain English.
Return valid JSON only with the shape:
{{
  "severity": "LOW|MEDIUM|HIGH|CRITICAL",
  "summary": "one sentence summary"
}}

Current incident:
{incident_context}
""".strip()


def _normalize_severity(value: Any) -> str:
    if not isinstance(value, str):
        return "MEDIUM"
    normalized = value.strip().upper()
    return normalized if normalized in VALID_SEVERITIES else "MEDIUM"


def _parse_anthropic_response(payload: Dict[str, Any]) -> Dict[str, Any]:
    content = payload.get("content") or []
    if not isinstance(content, list):
        raise ValueError("Anthropic response content not in expected list format")

    text_blocks = []
    for part in content:
        if isinstance(part, dict):
            if part.get("type") == "text":
                text_blocks.append(str(part.get("text", "")))
            elif isinstance(part.get("text"), str):
                text_blocks.append(part["text"])
    raw_text = "\n".join(text_blocks)
    return _extract_json_payload(raw_text)


def _parse_openai_response(payload: Dict[str, Any]) -> Dict[str, Any]:
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError("OpenAI response missing choices")
    message = choices[0].get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("OpenAI response content is not plain text")
    return _extract_json_payload(content)


def _parse_gemini_response(payload: Dict[str, Any]) -> Dict[str, Any]:
    candidates = payload.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini response missing candidates")

    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    text_blocks = []
    for part in parts:
        if isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str):
                text_blocks.append(text)
    raw_text = "\n".join(text_blocks)
    if not raw_text:
        raise ValueError("Gemini response text was empty")
    return _extract_json_payload(raw_text)


async def generate_triage(title: str, description: str, similar_incidents: Optional[List[SimilarIncident]] = None) -> Dict[str, Any]:
    provider = (os.getenv("LLM_PROVIDER") or "anthropic").lower()
    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )
    model_name = os.getenv("LLM_MODEL") or "gemini-2.5-flash"

    if not api_key:
        logger.warning("No API key found in environment")
        return _fallback_response(title, description, similar_incidents)

    logger.info(f"Starting triage with provider={provider}, model={model_name}")

    try:
        if provider == "anthropic":
            prompt = _build_prompt(title, description, similar_incidents)
            async with httpx.AsyncClient(timeout=20.0) as client:
                response = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": "claude-3-5-sonnet-20241022",
                        "max_tokens": 200,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                response.raise_for_status()
                payload = response.json()
                parsed = _parse_anthropic_response(payload)
        elif provider == "openai":
            prompt = _build_prompt(title, description, similar_incidents)
            async with httpx.AsyncClient(timeout=20.0) as client:
                response = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2,
                    },
                )
                response.raise_for_status()
                payload = response.json()
                parsed = _parse_openai_response(payload)
        elif provider == "gemini":
            prompt = _build_prompt(title, description, similar_incidents)
            if genai is None:
                logger.error("google-genai module not available")
                return _fallback_response(title, description, similar_incidents)

            logger.info(f"Initializing Gemini client with model: {model_name}")
            client = genai.Client(api_key=api_key)
            logger.info("Making Gemini API call...")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={"temperature": 0.2},
            )
            logger.info("Gemini API call succeeded")

            if hasattr(response, "model_dump"):
                payload = response.model_dump()
            else:
                payload = response
            parsed = _parse_gemini_response(payload)
        else:
            return _fallback_response(title, description, similar_incidents)

        severity = _normalize_severity(parsed.get("severity"))
        summary = str(parsed.get("summary") or "Incident requires review.")
        output: Dict[str, Any] = {
            "severity": severity,
            "summary": summary,
        }
        if similar_incidents is not None:
            output["similar_incidents"] = [
                {
                    "title": item.title,
                    "resolution_summary": item.resolution_summary,
                    "similarity_score": round(float(item.similarity_score), 2),
                }
                for item in similar_incidents
            ]
        return output
    except Exception as e:
        logger.error(f"LLM triage failed: {type(e).__name__}: {e}", exc_info=True)
        return _fallback_response(title, description, similar_incidents)
