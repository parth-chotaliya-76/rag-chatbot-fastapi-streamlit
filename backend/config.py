from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    llm_fallback_order: str = "openai,gemini,groq"
    data_dir: str = "./data"
    chroma_dir: str = "./data/chroma"
    max_upload_size_mb: int = 25
    chunk_size: int = 800
    chunk_overlap: int = 150
    default_top_k: int = 4
    max_top_k: int = 10
    memory_turns: int = 6
    cors_origins: str = "http://localhost:8501"

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def llm_providers(self) -> list[str]:
        supported = {"openai", "gemini", "groq"}
        providers = [
            provider.strip().lower()
            for provider in self.llm_fallback_order.split(",")
            if provider.strip()
        ]
        if not providers or any(provider not in supported for provider in providers):
            raise ValueError(
                "LLM_FALLBACK_ORDER must contain only openai, gemini, and groq."
            )
        return list(dict.fromkeys(providers))


@lru_cache
def get_settings() -> Settings:
    return Settings()
