from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pipeline.config.settings import Settings
from rag_pipeline.logging.logger import get_logger
from rag_pipeline.vectorstores.chroma_store import ChromaVectorStore


class IngestionService:
    """Ingestion workflow: directory loading -> splitting -> Chroma indexing."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        text_splitter: RecursiveCharacterTextSplitter,
        settings: Settings,
    ) -> None:
        self.vector_store = vector_store
        self.text_splitter = text_splitter
        self.settings = settings
        self.logger = get_logger(self.__class__.__name__)

    def run(self, source_path: str) -> None:
        docs = self._load_documents(source_path)
        if not docs:
            self.logger.warning("No PDF documents found under '%s'", source_path)
            return

        chunks = self.text_splitter.split_documents(docs)
        self.vector_store.add_documents(chunks)
        self.logger.info("Indexed %d source docs into %d chunks", len(docs), len(chunks))

    def _load_documents(self, source_path: str):
        path = Path(source_path)
        if path.is_file():
            return self._load_file(path)

        glob = "**/*.pdf" if self.settings.ingestion.recursive else "*.pdf"
        loader = self._build_directory_loader(source_path, glob, UnstructuredPDFLoader)
        try:
            return loader.load()
        except ModuleNotFoundError as exc:
            if exc.name != "unstructured_inference":
                raise
            self.logger.warning(
                "Missing optional dependency 'unstructured_inference'. "
                "Falling back to PyPDFLoader for ingestion."
            )
            fallback_loader = self._build_directory_loader(source_path, glob, PyPDFLoader)
            return fallback_loader.load()

    def _load_file(self, path: Path):
        try:
            return UnstructuredPDFLoader(str(path)).load()
        except ModuleNotFoundError as exc:
            if exc.name != "unstructured_inference":
                raise
            self.logger.warning(
                "Missing optional dependency 'unstructured_inference'. "
                "Falling back to PyPDFLoader for file: %s",
                path,
            )
            return PyPDFLoader(str(path)).load()

    @staticmethod
    def _build_directory_loader(source_path: str, glob: str, loader_cls):
        return DirectoryLoader(
            path=source_path,
            glob=glob,
            loader_cls=loader_cls,
            show_progress=True,
            use_multithreading=False,
            silent_errors=False,
        )
