from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


@dataclass(frozen=True)
class AppConfig:
    openai_api_key: str
    openai_model: str
    openai_embedding_model: str
    docai_processor_name: str
    docai_api_endpoint: str
    docai_max_pages_per_request: int
    docai_imageless_mode: bool

    @classmethod
    def from_env(cls) -> "AppConfig":
        location = os.getenv("GOOGLE_CLOUD_LOCATION", "us").strip()
        processor_name = os.getenv("GOOGLE_DOCUMENTAI_PROCESSOR_NAME", "").strip()
        if not processor_name:
            project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
            processor_id = os.getenv("GOOGLE_DOCUMENTAI_PROCESSOR_ID", "").strip()
            if project and processor_id:
                processor_name = (
                    f"projects/{project}/locations/{location}/processors/{processor_id}"
                )

        openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY is required.")
        if not processor_name:
            raise ValueError(
                "Google Document AI processor is required. Set GOOGLE_DOCUMENTAI_PROCESSOR_NAME "
                "or GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION + GOOGLE_DOCUMENTAI_PROCESSOR_ID."
            )

        docai_api_endpoint = os.getenv("GOOGLE_DOCUMENTAI_API_ENDPOINT", "").strip()
        if not docai_api_endpoint:
            # Prefer regional endpoint to avoid cross-region routing quirks.
            docai_api_endpoint = f"{location}-documentai.googleapis.com"

        return cls(
            openai_api_key=openai_api_key,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1").strip(),
            openai_embedding_model=os.getenv(
                "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
            ).strip(),
            docai_processor_name=processor_name,
            docai_api_endpoint=docai_api_endpoint,
            docai_max_pages_per_request=int(
                os.getenv("GOOGLE_DOCUMENTAI_MAX_PAGES_PER_REQUEST", "30").strip()
            ),
            docai_imageless_mode=_env_bool("GOOGLE_DOCUMENTAI_IMAGELESS_MODE", True),
        )


@dataclass(frozen=True)
class PipelinePaths:
    sop_docx: Path
    regulations_dir: Path
    artifacts_dir: Path

    @classmethod
    def defaults(cls) -> "PipelinePaths":
        return cls(
            sop_docx=Path("data/SoP/original.docx"),
            regulations_dir=Path("data/Regulations"),
            artifacts_dir=Path("artifacts"),
        )
