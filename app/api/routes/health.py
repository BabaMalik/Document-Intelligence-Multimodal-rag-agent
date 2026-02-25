from fastapi import APIRouter

from app.core.dependencies import get_chroma_client

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check():
    """Service health check with ChromaDB connectivity status."""
    try:
        client = get_chroma_client()
        collections = client.list_collections()
        chroma_status = "connected"
        collection_count = len(collections)
    except Exception as e:
        chroma_status = f"error: {str(e)}"
        collection_count = 0

    return {
        "status": "ok",
        "chromadb": chroma_status,
        "collections": collection_count,
    }
