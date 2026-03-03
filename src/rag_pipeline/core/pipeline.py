from __future__ import annotations

from rag_pipeline.logging.logger import get_logger
from rag_pipeline.services.ingestion_service import IngestionService
from rag_pipeline.services.query_service import QueryService


class RAGPipeline:
    """High-level API to ingest corpus and serve user queries."""

    def __init__(self, ingestion_service: IngestionService, query_service: QueryService) -> None:
        self.ingestion_service = ingestion_service
        self.query_service = query_service
        self.logger = get_logger(self.__class__.__name__)

    def ingest(self, source_path: str) -> None:
        self.logger.info("Starting ingestion for source path: %s", source_path)
        self.ingestion_service.run(source_path)
        self.logger.info("Ingestion completed")

    def answer(self, query: str) -> dict[str, str]:
        self.logger.info("Received query")
        return self.query_service.run(query)
