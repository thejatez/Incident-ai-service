import os
import json
import logging
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
import httpx

from llm_client import generate_triage
from models import IncidentTriageRequest, IncidentTriageResponse, IndexIncidentRequest
from rag import IncidentRAG
from kafka_consumer import incident_consumer
from kafka import KafkaProducer

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Incident AI Triage Service")
rag = IncidentRAG()

kafka_producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)


@app.on_event("startup")
async def startup_event():
    logger.info("AI Triage Service starting...")
    incident_consumer.start()
    logger.info("All services initialized")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("AI Triage Service shutting down...")
    incident_consumer.stop()


@app.get("/health")
async def health_check() -> dict:
    logger.info("Health check requested")
    return {"status": "healthy", "service": "ai-triage-service"}


@app.post("/triage", response_model=IncidentTriageResponse)
async def triage_incident(payload: IncidentTriageRequest) -> IncidentTriageResponse:
    logger.info("=" * 80)
    logger.info("TRIAGE REQUEST RECEIVED")
    logger.info("=" * 80)
    logger.info(f"Title: {payload.title}")
    logger.info(f"Description: {payload.description}")
    
    similar = rag.query_similar_incidents(payload.title, payload.description, limit=3)
    logger.info(f"Found {len(similar)} similar incidents from RAG")
    
    logger.info("Calling Gemini LLM for triage classification...")
    triage = await generate_triage(payload.title, payload.description, similar)
    
    visible_similar = similar

    response = IncidentTriageResponse(
        severity=triage.get("severity", "MEDIUM"),
        summary=str(triage.get("summary") or "Incident requires review."),
        status="OPEN",
        similar_incidents=visible_similar,
    )

    if not response.severity:
        response.severity = "MEDIUM"
    
    logger.info("=" * 80)
    logger.info("TRIAGE RESPONSE GENERATED")
    logger.info("=" * 80)
    logger.info(f"Severity: {response.severity}")
    logger.info(f"Summary: {response.summary}")
    logger.info(f"Similar Incidents Count: {len(response.similar_incidents or [])}")
    
    try:
        kafka_payload = {
            'incidentId': payload.incident_id,
            'title': payload.title,
            'severity': response.severity,
            'summary': response.summary,
            'status': response.status,
            'similar_incidents': [
                {
                    'title': item.title,
                    'resolution_summary': item.resolution_summary,
                    'similarity_score': item.similarity_score,
                }
                for item in (visible_similar or [])
            ],
        }
        kafka_producer.send('incident-triage-response', kafka_payload)
        logger.info("Triage response published to Kafka (incident-triage-response topic) with incidentId=%s", payload.incident_id)
    except Exception as e:
        logger.error(f"Failed to publish to Kafka: {e}")
    
    logger.info("=" * 80)
    return response


@app.post("/index-incident")
async def index_incident(payload: IndexIncidentRequest) -> dict:
    logger.info("=" * 80)
    logger.info("INDEX INCIDENT REQUEST RECEIVED")
    logger.info("=" * 80)
    logger.info(f"Incident ID: {payload.incident_id}")
    logger.info(f"Title: {payload.title}")
    logger.info(f"Description: {payload.description}")
    logger.info(f"Resolution: {payload.resolution}")
    
    rag.index_incident(payload.incident_id, payload.title, payload.description, payload.resolution)
    
    logger.info(f"Incident {payload.incident_id} indexed in RAG")
    logger.info("=" * 80)
    
    return {"status": "indexed", "incident_id": payload.incident_id}


if __name__ == "__main__":
    import uvicorn

    logger.info("Starting Incident AI Triage Service on http://0.0.0.0:8000")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
