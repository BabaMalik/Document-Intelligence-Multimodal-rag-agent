from __future__ import annotations

import os
import logging
from typing import Optional

import chromadb
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from openai import AsyncOpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)

# Singleton instances
_chroma_client: Optional[chromadb.PersistentClient] = None
_embeddings: Optional[OpenAIEmbeddings] = None
_llm: Optional[ChatOpenAI] = None
_openai_async: Optional[AsyncOpenAI] = None


async def init_resources():
    """Initialize all singleton resources on application startup."""
    global _chroma_client, _embeddings, _llm, _openai_async

    # Ensure data directories exist
    for dir_path in [settings.chroma_persist_dir, settings.upload_dir, settings.image_asset_dir]:
        os.makedirs(dir_path, exist_ok=True)

    # ChromaDB persistent client
    _chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    logger.info(f"ChromaDB initialized at {settings.chroma_persist_dir}")

    # OpenAI embeddings
    _embeddings = OpenAIEmbeddings(
        openai_api_key=settings.openai_api_key,
        model=settings.embedding_model,
    )
    logger.info(f"Embeddings initialized with {settings.embedding_model}")

    # LLM
    _llm = ChatOpenAI(
        model=settings.openai_model,
        openai_api_key=settings.openai_api_key,
        temperature=0,
    )
    logger.info(f"LLM initialized with {settings.openai_model}")

    # Async OpenAI client (for vision and evaluation)
    _openai_async = AsyncOpenAI(api_key=settings.openai_api_key)


async def shutdown_resources():
    """Cleanup resources on application shutdown."""
    global _chroma_client, _openai_async
    _chroma_client = None
    _openai_async = None
    logger.info("Resources cleaned up")


def get_chroma_client() -> chromadb.PersistentClient:
    assert _chroma_client is not None, "ChromaDB not initialized. Call init_resources first."
    return _chroma_client


def get_embeddings() -> OpenAIEmbeddings:
    assert _embeddings is not None, "Embeddings not initialized. Call init_resources first."
    return _embeddings


def get_llm() -> ChatOpenAI:
    assert _llm is not None, "LLM not initialized. Call init_resources first."
    return _llm


def get_openai_async() -> AsyncOpenAI:
    assert _openai_async is not None, "AsyncOpenAI not initialized. Call init_resources first."
    return _openai_async
