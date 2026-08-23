from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class IncidentTriageRequest(BaseModel):
    incident_id: Optional[int] = Field(default=None, description="Incident ID from the originating Java record, used for response matching")
    title: str = Field(..., min_length=1, description="Incident title")
    description: str = Field(..., min_length=1, description="Incident description")
    include_similar_incidents: bool = Field(
        default=False,
        description="Deprecated: similar incidents are kept internal and never returned to the UI."
    )


class SimilarIncident(BaseModel):
    title: str
    resolution_summary: str
    similarity_score: float


class IncidentTriageResponse(BaseModel):
    severity: str = Field(..., description="LOW | MEDIUM | HIGH | CRITICAL")
    summary: str
    status: str = Field(default="OPEN", description="Current ticket lifecycle state from AI triage")
    similar_incidents: Optional[List[SimilarIncident]] = None


class IndexIncidentRequest(BaseModel):
    incident_id: int = Field(..., description="Unique incident identifier")
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    resolution: str = Field(..., min_length=1)
