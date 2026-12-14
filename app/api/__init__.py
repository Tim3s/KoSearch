"""FastAPI route modules and public request/response schemas."""

from app.api.schemas import (
    DocumentInput,
    EvaluateRequest,
    IndexDocumentsRequest,
    SearchHit,
    SearchMethod,
    SearchRequest,
    SearchResponse,
)
from app.api.dependencies import get_search_service

__all__ = [
    "DocumentInput",
    "EvaluateRequest",
    "IndexDocumentsRequest",
    "get_search_service",
    "SearchHit",
    "SearchMethod",
    "SearchRequest",
    "SearchResponse",
]
