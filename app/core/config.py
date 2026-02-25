from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # Storage paths
    chroma_persist_dir: str = "./data/chromadb"
    sqlite_url: str = "sqlite:///./data/docstore.db"
    upload_dir: str = "./data/uploads"
    image_asset_dir: str = "./data/images"

    # Chunking parameters
    parent_chunk_size: int = 2000
    parent_chunk_overlap: int = 200
    child_chunk_size: int = 400
    child_chunk_overlap: int = 50

    # Retrieval parameters
    top_k_per_collection: int = 5
    top_k_final: int = 10

    # Logging
    log_level: str = "INFO"


settings = Settings()
