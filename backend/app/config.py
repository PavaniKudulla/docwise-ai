import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")


def setting(name: str, default, kind=str):
    return field(default_factory=lambda: kind(os.getenv(name, "").strip() or default))


@dataclass
class Settings:
    # AI service that writes the answers (any OpenAI-compatible API)
    llm_base_url: str = setting("LLM_BASE_URL", "")
    llm_api_key: str = setting("LLM_API_KEY", "")
    llm_model: str = setting("LLM_MODEL", "")
    # Used when the first AI service fails.
    backup_base_url: str = setting("BACKUP_LLM_BASE_URL", "")
    backup_api_key: str = setting("BACKUP_LLM_API_KEY", "")
    backup_model: str = setting("BACKUP_LLM_MODEL", "")
    vision_model: str = setting("VISION_MODEL", "")
    ai_answers_per_day: int = setting("AI_ANSWERS_PER_DAY", 300, int)

    # Models that run on this computer.
    # light: a 16 MB model that installs with the app. Fast, no download.
    # full: larger embeddings and a neural reranker. Downloads about 150 MB, slower.
    search_models: str = setting("SEARCH_MODELS", "light")
    downloads: str = setting("MODEL_DOWNLOADS", "on")
    embed_model: str = setting("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    rerank_model: str = setting("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    whisper_model: str = setting("WHISPER_MODEL", "base")
    embed_batch: int = setting("EMBED_BATCH", 32, int)

    # Search
    candidates: int = setting("CANDIDATES", 20, int)  # passages the reranker reads
    top_k: int = setting("TOP_K", 4, int)  # passages the AI reads
    neighbours: int = setting("NEIGHBOURS", "1", int)  # passages before and after each one that the AI also reads
    section_chars: int = setting("SECTION_CHARS", 4000, int)  # the AI reads a whole section up to this length
    whole_chars: int = setting("WHOLE_DOCUMENT_CHARS", 40000, int)  # shorter documents are read by the AI from start to end
    check_answers: str = setting("CHECK_ANSWERS", "on")  # a second AI call checks each AI answer against its sources
    min_rerank: float = setting("MIN_RERANK", -2.0, float)  # below this score: "not found" (full models only)
    min_image_similarity: float = setting("MIN_IMAGE_SIMILARITY", 0.25, float)

    db_path: str = setting("DB_PATH", str(BACKEND_DIR / "data" / "answer_desk_v3.db"))
    # Embeddings. With no URL, Qdrant runs inside this program and saves to the folder.
    qdrant_url: str = setting("QDRANT_URL", "")
    qdrant_api_key: str = setting("QDRANT_API_KEY", "")
    qdrant_path: str = setting("QDRANT_PATH", str(BACKEND_DIR / "data" / "qdrant"))
    max_file_mb: int = setting("MAX_FILE_MB", 100, int)
    max_documents: int = setting("MAX_DOCUMENTS", 10, int)
    max_chunks_per_document: int = setting("MAX_CHUNKS_PER_DOCUMENT", 5000, int)

    @property
    def ai_services(self) -> list[tuple[str, str, str]]:
        """(address, key, model) of each AI service that is filled in, in the order to try them."""
        services = [(self.llm_base_url, self.llm_api_key, self.llm_model),
                    (self.backup_base_url, self.backup_api_key, self.backup_model)]
        return [s for s in services if all(s)]

    @property
    def has_llm(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)
