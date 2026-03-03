from __future__ import annotations

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pipeline.config.settings import get_settings
from rag_pipeline.core.pipeline import RAGPipeline
from rag_pipeline.logging.logger import configure_logging, get_logger
from rag_pipeline.services.ingestion_service import IngestionService
from rag_pipeline.services.query_service import QueryService
from rag_pipeline.vectorstores.chroma_store import ChromaVectorStore


def create_rag_app() -> RAGPipeline:
    """Build and return the LangChain-based RAG pipeline."""
    settings = get_settings()
    configure_logging(settings.app.log_level, settings.app.log_dir)
    logger = get_logger(__name__)
    logger.info("Bootstrapping RAG application for environment=%s", settings.app.environment)

    embedding_model = HuggingFaceEmbeddings(
        model_name=settings.embedding.model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = ChromaVectorStore(config=settings.vector_store, embedding_function=embedding_model)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunking.chunk_size,
        chunk_overlap=settings.chunking.chunk_overlap,
    )
    retriever = vector_store.as_retriever(top_k=settings.retrieval.top_k)
    llm = ChatOllama(
        model=settings.llm.model,
        base_url=settings.llm.base_url,
        temperature=settings.llm.temperature,
        num_predict=settings.llm.max_tokens,
    )

    ingestion_service = IngestionService(
        vector_store=vector_store,
        text_splitter=text_splitter,
        settings=settings,
    )
    query_service = QueryService(
        retriever=retriever,
        llm=llm,
        top_k=settings.retrieval.top_k,
        visible_top_chunks=settings.retrieval.visible_top_chunks,
    )

    logger.info(
        "Configured retrieval: similarity search top_k=%d, visible_top_chunks=%d",
        settings.retrieval.top_k,
        settings.retrieval.visible_top_chunks,
    )
    return RAGPipeline(ingestion_service=ingestion_service, query_service=query_service)
