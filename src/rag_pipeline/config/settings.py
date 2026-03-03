from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

_DEFAULT_PARAM_FILE = "params.yaml"
_PARAM_ENV_VAR = "RAG_PARAMS_PATH"


class AppConfig(BaseModel):
    name: str
    environment: Literal["dev", "staging", "prod"]
    log_level: str
    log_dir: str
    data_dir: str


class LLMConfig(BaseModel):
    provider: str
    model: str
    base_url: str
    temperature: float
    max_tokens: int
    timeout_seconds: int
    streaming: bool


class EmbeddingConfig(BaseModel):
    provider: str
    model: str
    batch_size: int


class VectorStoreConfig(BaseModel):
    provider: Literal["chroma"]
    persist_directory: str
    collection_name: str
    distance_metric: Literal["cosine", "l2", "ip"]


class RetrievalConfig(BaseModel):
    top_k: int
    visible_top_chunks: int
    score_threshold: float


class ChunkingConfig(BaseModel):
    strategy: str
    chunk_size: int
    chunk_overlap: int


class IngestionConfig(BaseModel):
    source_type: str
    supported_extensions: list[str] = Field(default_factory=list)
    recursive: bool


class Settings(BaseModel):
    app: AppConfig
    llm: LLMConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    retrieval: RetrievalConfig
    chunking: ChunkingConfig
    ingestion: IngestionConfig

    params_path: Path


def _resolve_params_file(explicit_path: str | Path | None = None) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser()
    else:
        path = Path(os.getenv(_PARAM_ENV_VAR, _DEFAULT_PARAM_FILE)).expanduser()
    return path.resolve()


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file '{path}' was not found. "
            f"Create {_DEFAULT_PARAM_FILE} or set {_PARAM_ENV_VAR}."
        )
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML in '{path}' must be a mapping/object.")
    return data


@lru_cache(maxsize=1)
def get_settings(params_path: str | Path | None = None) -> Settings:
    path = _resolve_params_file(params_path)
    payload = _load_yaml(path)
    try:
        return Settings(**payload, params_path=path)
    except ValidationError as exc:
        raise ValueError(f"Invalid configuration at '{path}': {exc}") from exc


def reload_settings(params_path: str | Path | None = None) -> Settings:
    get_settings.cache_clear()
    return get_settings(params_path=params_path)
