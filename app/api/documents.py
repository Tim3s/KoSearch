"""Document indexing endpoint."""

from fastapi import APIRouter, Depends

from app import Document
from app.api import IndexDocumentsRequest, get_search_service
from app.services import SearchService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/index")
def index_documents(
    request: IndexDocumentsRequest,
    service: SearchService = Depends(get_search_service),
) -> dict[str, float | int | None | str]:
    """Replace the current in-memory document set and return index counts and timings."""
    documents = [Document(item.document_id, item.text, item.title) for item in request.documents]
    timings = service.index_documents(documents)
    return {"status": "indexed", **timings}
