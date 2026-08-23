from __future__ import annotations

import os
import shutil
from typing import List, Sequence

import chromadb
from google import genai

from models import SimilarIncident


class GeminiEmbeddingFunction:
    def __init__(self, api_key: str | None = None, model_name: str = "gemini-embedding-001") -> None:
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("LLM_API_KEY")
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None

    def name(self) -> str:
        return self.model_name

    def _embed(self, texts: Sequence[str]) -> List[List[float]]:
        if self.client is None:
            raise ValueError("No Gemini API key available for embedding generation")

        normalized = [str(text).strip() for text in texts if str(text).strip()]
        if not normalized:
            return [[]]

        response = self.client.models.embed_content(model=self.model_name, contents=normalized)
        embeddings = getattr(response, "embeddings", None)
        if embeddings is None:
            raise ValueError("Gemini embedding response missing embeddings")

        result: List[List[float]] = []
        for item in embeddings:
            values = getattr(item, "values", None)
            if values is None and isinstance(item, dict):
                values = item.get("values")
            if values is None:
                raise ValueError("Embedded item missing values")
            result.append(list(values))
        return result

    def __call__(self, input: str | Sequence[str]) -> List[float] | List[List[float]]:
        if isinstance(input, str):
            return self.embed_query(input)
        if isinstance(input, Sequence) and not isinstance(input, (bytes, bytearray)):
            texts = [str(item) for item in input]
            return self._embed(texts)
        raise TypeError(f"Unsupported embedding input type: {type(input).__name__}")

    def embed_documents(self, documents: Sequence[str]) -> List[List[float]]:
        return self._embed(list(documents))

    def embed_query(self, input: str) -> List[float]:
        result = self._embed([input])
        return result[0] if result and result[0] else []


class IncidentRAG:
    def __init__(self, collection_name: str = "incident_triage"):
        self.persist_directory = os.getenv("CHROMA_PERSIST_DIR", os.path.join(os.getcwd(), ".chroma_db_gemini"))

        for legacy_dir in [
            os.path.join(os.getcwd(), ".chroma_db"),
            os.path.join(os.getcwd(), ".chroma_db_gemini"),
        ]:
            if legacy_dir != self.persist_directory and os.path.exists(legacy_dir):
                shutil.rmtree(legacy_dir, ignore_errors=True)

        self._reset_persisted_store()
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.embedding_function = GeminiEmbeddingFunction()
        self.collection_name = collection_name

        try:
            self.collection = self._get_or_rebuild_collection()
        except Exception:
            self._reset_persisted_store()
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            self.collection = self._get_or_rebuild_collection()

    def _reset_persisted_store(self) -> None:
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory, ignore_errors=True)

    def _get_or_rebuild_collection(self):
        marker = {"embedding_model": self.embedding_function.model_name}

        try:
            existing = self.client.get_collection(name=self.collection_name)
            current_meta = existing.metadata or {}
            if current_meta.get("embedding_model") == self.embedding_function.model_name:
                return existing
        except Exception:
            existing = None

        if existing is not None:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass

        return self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata=marker,
        )

    @staticmethod
    def _build_embedding_text(title: str, description: str) -> str:
        return "\n".join(part for part in [title.strip(), description.strip()] if part and part.strip())

    def index_incident(self, incident_id: int, title: str, description: str, resolution: str) -> None:
        combined = self._build_embedding_text(title, description)

        try:
            self.collection.delete(ids=[str(incident_id)])
        except Exception:
            pass

        embedding = self.embedding_function.embed_query(combined)
        self.collection.add(
            embeddings=[embedding],
            documents=[combined],
            metadatas=[{
                "incident_id": incident_id,
                "title": title,
                "resolution": resolution,
            }],
            ids=[str(incident_id)],
        )

    def query_similar_incidents(self, title: str, description: str, limit: int = 3, min_similarity: float = 0.40) -> List[SimilarIncident]:
        query_text = self._build_embedding_text(title, description)
        query_embedding = self.embedding_function.embed_query(query_text)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=limit,
            include=["documents", "metadatas", "distances"],
        )

        items: List[SimilarIncident] = []
        documents = results.get("documents") or []
        metadatas = results.get("metadatas") or []
        distances = results.get("distances") or []

        for i, doc_list in enumerate(documents):
            for j, _ in enumerate(doc_list):
                meta = (metadatas[i][j] if i < len(metadatas) and j < len(metadatas[i]) else {})
                distance = distances[i][j] if i < len(distances) and j < len(distances[i]) else 0.0
                title_value = str(meta.get("title") or "Past incident")
                resolution_summary = str(meta.get("resolution") or "No resolution recorded")
                similarity = max(0.0, 1.0 - float(distance))

                if similarity >= min_similarity:
                    items.append(
                        SimilarIncident(
                            title=title_value,
                            resolution_summary=resolution_summary,
                            similarity_score=round(similarity, 2),
                        )
                    )
        return items
