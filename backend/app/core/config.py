from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    PROJECT_NAME: str = "Lumen Search Lab"
    QDRANT_HOST: str = "localhost"
    QDRANT_HTTP_PORT: int = 6333
    QDRANT_GRPC_PORT: int = 6334
    PREFER_GRPC: bool = True
    COLLECTION_NAME: str = "benchmark_collection"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    VECTOR_DIMENSION: int = 384
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"
    INDEX_READY_TIMEOUT_SEC: float = 120.0
    MAX_UPLOAD_BYTES: int = 15 * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]


settings = Settings()
