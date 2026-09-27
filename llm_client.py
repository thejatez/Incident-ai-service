import os
import json
import logging
from typing import Any, Dict, List, Optional
from openai import AsyncOpenAI
from models import SimilarIncident
from dotenv import load_dotenv
load_dotenv()


logger = logging.getLogger(__name__)

VALID_SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

def _fallback_response(title: str, description: str, similar_incidents: Optional[List[SimilarIncident]] = None) -> Dict[str, Any]:
    """Graceful degradation fallback if the LLM provider fails."""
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

def _build_prompt(title: str, description: str, similar_incidents: Optional[List[SimilarIncident]] = None) -> str:
    """Builds user context incorporating RAG similar incidents."""
    incident_context = f"Title: {title}\nDescription: {description}"
    if similar_incidents:
        examples = "\n".join(
            f"- {item.title}: {item.resolution_summary} (similarity={item.similarity_score:.2f})"
            for item in similar_incidents
        )
        incident_context += f"\n\nSimilar historical incidents:\n{examples}\nUse these as contextual hints but prioritize the current incident."

    return incident_context

def _normalize_severity(value: Any) -> str:
    if not isinstance(value, str):
        return "MEDIUM"
    normalized = value.strip().upper()
    return normalized if normalized in VALID_SEVERITIES else "MEDIUM"

async def generate_triage(
    title: str,
    description: str,
    similar_incidents: Optional[List[SimilarIncident]] = None
) -> Dict[str, Any]:
    provider = (os.getenv("LLM_PROVIDER") or "gemini").lower()
    
    # Configure client based on provider
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        model = os.getenv("LLM_MODEL") or "gemini-3.8-flash"
    else:  # default to openai
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        base_url = None  # uses default https://api.openai.com/v1
        model = os.getenv("LLM_MODEL") or "gpt-4o-mini"

    if not api_key:
        logger.warning("No API key configured for LLM triage")
        return _fallback_response(title, description, similar_incidents)

    logger.info(f"Starting triage with provider={provider}, model={model}")

    # Initialize AsyncOpenAI client
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert triage assistant for an incident management system.\n"
                "Classify the incident severity as exactly one of: LOW, MEDIUM, HIGH, CRITICAL.\n"
                "Write a one-sentence summary of the incident in plain English.\n"
                "You must respond ONLY with a valid JSON object in this exact shape:\n"
                "{\"severity\": \"LOW|MEDIUM|HIGH|CRITICAL\", \"summary\": \"one sentence summary\"}"
            )
        },
        {
            "role": "user",
            "content": _build_prompt(title, description, similar_incidents)
        }
    ]

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        parsed = json.loads(content)

        output: Dict[str, Any] = {
            "severity": _normalize_severity(parsed.get("severity")),
            "summary": str(parsed.get("summary") or "Incident requires review."),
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
