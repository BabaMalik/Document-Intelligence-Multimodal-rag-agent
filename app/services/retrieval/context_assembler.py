import logging

from langchain_core.documents import Document

logger = logging.getLogger(__name__):


class ContextAssembler:
    """Builds the final context string for LLM generation.

    Formats parent documents with numbered source markers,
    content type labels, and page references.
    """

    def assemble(
        self, parent_docs: list[Document], max_context_length: int = 8000
    ) -> tuple[str, list[dict]]:
        """Assemble numbered context from parent documents.

        Args:
            parent_docs: Parent documents ordered by relevance
            max_context_length: Maximum total context length in characters

        Returns:
            Tuple of (context_string, source_references)
        """
        sections = []
        sources = []
        current_length = 0

        for idx, doc in enumerate(parent_docs, 1):
            content_type = doc.metadata.get("content_type", "text")
            page = doc.metadata.get("page", "unknown")
            source_file = doc.metadata.get("source", "unknown")

            # Format the source header
            type_label = {
                "text": "Text",
                "table": "Table",
                "image": "Image Description",
            }.get(content_type, "Content")

            header = f"[Source {idx}] ({type_label} - Page {page} - {source_file})"
            content = doc.page_content.strip()

            section = f"{header}\n{content}\n"

            # Check length limit
            if current_length + len(section) > max_context_length:
                # Add truncated version if we haven't added anything yet
                if not sections:
                    remaining = max_context_length - current_length
                    section = f"{header}\n{content[:remaining]}...\n"
                    sections.append(section)
                    sources.append({
                        "content": content[:200] + "..." if len(content) > 200 else content,
                        "source_type": content_type,
                        "page": page if isinstance(page, int) else None,
                        "source_file": source_file,
                    })
                break

            sections.append(section)
            current_length += len(section)

            sources.append({
                "content": content[:200] + "..." if len(content) > 200 else content,
                "source_type": content_type,
                "page": page if isinstance(page, int) else None,
                "source_file": source_file,
            })

        context = "\n---\n".join(sections)
        logger.info(f"Assembled context: {len(sections)} sources, {len(context)} chars")
        return context, sources
