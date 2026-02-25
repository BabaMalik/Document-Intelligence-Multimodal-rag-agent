from langchain_openai import OpenAIEmbeddings


class EmbeddingService:
    """Wraps OpenAI embedding generation for all modalities.

    All content types (text, table descriptions, image descriptions)
    use the same embedding model to share a unified vector space.
    """

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=api_key,
            model=model,
        )

    def get_embedding_function(self) -> OpenAIEmbeddings:
        return self.embeddings
