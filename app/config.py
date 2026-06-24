from functools import lru_cache
from pathlib import Path
import os

from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parents[1] / ".env")


class Settings:
    def __init__(
        self,
        model_dir: Path | str | None = None,
        resume_ner_model_dir: Path | str | None = None,
        top_k_default: int | None = None,
        top_k_max: int | None = None,
    ) -> None:
        self.model_dir = Path(
            model_dir
            or os.getenv("AI_ENGINE_MODEL_DIR", "models/recruitment")
        )
        self.resume_ner_model_dir = Path(
            resume_ner_model_dir
            or os.getenv(
                "AI_ENGINE_RESUME_NER_MODEL_DIR",
                "../ModelsAI/resume_ner_final",
            )
        )
        self.top_k_default = top_k_default or int(
            os.getenv("AI_ENGINE_TOP_K_DEFAULT", "5")
        )
        self.top_k_max = top_k_max or int(os.getenv("AI_ENGINE_TOP_K_MAX", "50"))

        if self.top_k_default < 1:
            raise ValueError("AI_ENGINE_TOP_K_DEFAULT must be at least 1")
        if self.top_k_max < self.top_k_default:
            raise ValueError(
                "AI_ENGINE_TOP_K_MAX must be greater than or equal to the default"
            )

    @property
    def resolved_model_dir(self) -> Path:
        if self.model_dir.is_absolute():
            return self.model_dir

        backend_dir = Path(__file__).resolve().parents[1]
        return (backend_dir / self.model_dir).resolve()

    @property
    def resolved_resume_ner_model_dir(self) -> Path:
        if self.resume_ner_model_dir.is_absolute():
            return self.resume_ner_model_dir

        backend_dir = Path(__file__).resolve().parents[1]
        return (backend_dir / self.resume_ner_model_dir).resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_host() -> str:
    return os.getenv("AI_ENGINE_HOST", "0.0.0.0")


def get_port() -> int:
    return int(os.getenv("AI_ENGINE_PORT", "1307"))
