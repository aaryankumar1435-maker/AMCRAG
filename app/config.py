"""Configuration management for Document Processing & Knowledge Base module."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Central configuration for pipeline execution and file paths."""

    # Base workspace directory (defaults to current working directory)
    base_dir: Path = Field(default_factory=Path.cwd)

    # Directories relative to base_dir or absolute
    uploads_dir: Path = Field(default=Path("data/uploads"))
    processed_dir: Path = Field(default=Path("data/processed"))
    page_images_dir: Path = Field(default=Path("data/page_images"))

    # Chunking parameters
    chunk_size: int = Field(
        default=800,
        description="Target maximum characters per chunk",
        gt=50,
    )
    chunk_overlap: int = Field(
        default=150,
        description="Character overlap between consecutive chunks",
        ge=0,
    )

    # Page images
    render_dpi: int = Field(
        default=150,
        description="DPI resolution for rendering PDF pages to images",
        ge=72,
        le=600,
    )
    image_format: str = Field(default="png", description="Format of rendered images")

    # Scanned PDF detection heuristics
    ocr_min_chars_per_page: int = Field(
        default=40,
        description="Minimum extracted characters before flagging page/document as potentially scanned/requiring OCR",
    )
    ocr_min_doc_chars: int = Field(
        default=100,
        description="Minimum total extracted characters across all pages to pass scanned check",
    )

    # Extraction settings
    prefer_docling: bool = Field(
        default=True,
        description="Whether to attempt Docling extraction first before falling back to PyMuPDF",
    )

    # -----------------------------------------------------------------------
    # Web app (upload documents and ask questions)
    # -----------------------------------------------------------------------
    library_dir: Path = Field(
        default=Path("data/library"),
        description="Everything the web app stores: uploads, page images, chunks, and search index.",
    )
    max_upload_mb: int = Field(default=50, description="Largest file the web app accepts, in MB.", gt=0)
    dense_model_name: str = Field(
        default="BAAI/bge-base-en-v1.5",
        description="Sentence-transformers model used for semantic search.",
    )
    llm_url: str = Field(
        default="http://127.0.0.1:11434",
        description="Ollama server that writes the answers (local, or https://ollama.com).",
    )
    llm_model: str = Field(default="llama3.2:latest", description="Ollama model that writes the answers.")
    llm_api_key: str = Field(default="", description="Only needed for Ollama Cloud.", repr=False)
    read_images: bool = Field(
        default=True,
        description="Read scanned pages and figures in uploads, so they can be searched.",
    )
    vision_model: str = Field(
        default="qwen2.5vl:3b",
        description="Ollama vision model that describes figures. Empty to only read the words in them.",
    )
    vision_url: str = Field(default="", description="Ollama server for the vision model, if not llm_url.")
    vision_max_images: int = Field(
        default=40,
        description="Most images described per document. The words are still read in the rest.",
        ge=0,
    )
    reranker_model: str = Field(
        default="",
        description="Cross-encoder that reorders search results: a Hugging Face name or a folder. Empty to skip it.",
    )
    crag_evaluator: Literal["heuristic", "t5"] = Field(
        default="heuristic",
        description="How CRAG scores evidence: 'heuristic' (word overlap and similarity) or 't5' (slower).",
    )
    crag_t5_model: str = Field(
        default="Mindie/CRAG-Evaluator",
        description="T5 checkpoint for CRAG: a Hugging Face name or a folder.",
    )
    answer_max_sources: int = Field(
        default=6,
        description="Maximum number of passages given to the answer model.",
        gt=0,
    )

    model_config = {
        "env_prefix": "AMCRAG_",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
        "arbitrary_types_allowed": True,
    }

    def get_uploads_path(self) -> Path:
        """Resolve and ensure uploads directory exists."""
        p = self.uploads_dir if self.uploads_dir.is_absolute() else self.base_dir / self.uploads_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_processed_path(self) -> Path:
        """Resolve and ensure processed directory exists."""
        p = self.processed_dir if self.processed_dir.is_absolute() else self.base_dir / self.processed_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_page_images_path(self) -> Path:
        """Resolve and ensure page images directory exists."""
        p = self.page_images_dir if self.page_images_dir.is_absolute() else self.base_dir / self.page_images_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_library_path(self) -> Path:
        """Resolve and ensure the web app's storage directory exists."""
        p = self.library_dir if self.library_dir.is_absolute() else self.base_dir / self.library_dir
        p.mkdir(parents=True, exist_ok=True)
        return p


default_settings = Settings()
