import logging
import uuid

from app.models.schemas import QueryResponse, SourceReference
from app.services.retrieval.multi_collection_retriever import MultiCollectionRetriever
from app.services.retrieval.parent_retriever import ParentDocumentLookup
from app.services.retrieval.context_assembler import ContextAssembler
from app.services.retrieval.generation_service import GenerationService

logger = logging.getLogger(__name__)


class QueryPipeline:
    """End-to-end query execution pipeline.

    1. Multi-collection retrieval with RRF fusion
    2. Parent document lookup for full context
    3. Context assembly with source numbering
    4. LLM generation with citations
    """

    def __init__(
        self,
        multi_retriever: MultiCollectionRetriever,
        parent_lookup: ParentDocumentLookup,
        context_assembler: ContextAssembler,
        generation_service: GenerationService,
    ):
        self.multi_retriever = multi_retriever
        self.parent_lookup = parent_lookup
        self.context_assembler = context_assembler
        self.generation_service = generation_service

    async def execute(self, question: str, top_k: int = 10) -> QueryResponse:
        """Execute the full query pipeline.

        Args:
            question: Natural language question
            top_k: Number of results to retrieve

        Returns:
            QueryResponse with answer, sources, and metadata
        """
        query_id = str(uuid.uuid4())
        logger.info(f"Query pipeline started (query_id={query_id}): {question[:100]}")

        # Step 1: Retrieve relevant child chunks across all collections
        self.multi_retriever.top_k_final = top_k
        child_docs = self.multi_retriever.retrieve(question)

        if not child_docs:
            return QueryResponse(
                query_id=query_id,
                answer="No relevant documents found for your question. Please try rephrasing or ensure documents have been ingested.",
                sources=[],
                evaluation=None,
            )

        # Step 2: Look up parent documents for full context
        parent_docs = self.parent_lookup.get_parents(child_docs)

        # Step 3: Assemble context with numbered sources
        context, source_refs = self.context_assembler.assemble(parent_docs)

        # Step 4: Generate answer with citations
        answer = await self.generation_service.generate(question, context)

        # Build source references
        sources = [
            SourceReference(
                content=ref["content"],
                source_type=ref["source_type"],
                page=ref["page"],
                source_file=ref["source_file"],
            )
            for ref in source_refs
        ]

        # Store contexts for potential evaluation
        self._last_contexts = [doc.page_content for doc in parent_docs]
        self._last_query_id = query_id

        logger.info(f"Query pipeline completed (query_id={query_id})")

        return QueryResponse(
            query_id=query_id,
            answer=answer,
            sources=sources,
            evaluation=None,
        )

    def get_last_contexts(self) -> list[str]:
        """Get contexts from the last query for evaluation."""
        return getattr(self, "_last_contexts", [])
