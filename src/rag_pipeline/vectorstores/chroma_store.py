from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_pipeline.config.settings import VectorStoreConfig
from rag_pipeline.logging.logger import get_logger


class ChromaVectorStore:
    """LangChain Chroma wrapper used as the system vector store."""

    def __init__(self, config: VectorStoreConfig, embedding_function: Embeddings) -> None:
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        persist_dir = Path(config.persist_directory).resolve()
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.store = Chroma(
            collection_name=config.collection_name,
            embedding_function=embedding_function,
            persist_directory=str(persist_dir),
            collection_metadata={"hnsw:space": config.distance_metric},
        )
        self.logger.info("Connected to Chroma collection: %s", config.collection_name)

    def add_documents(self, documents: list[Document]) -> None:
        if not documents:
            return
        self.store.add_documents(documents)

    def as_retriever(self, top_k: int):
        return self.store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )
