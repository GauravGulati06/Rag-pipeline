from __future__ import annotations

from rag_pipeline import create_rag_app
from rag_pipeline.config.settings import get_settings

# Set True only when you want to re-index PDFs before asking.
INGEST_BEFORE_QUESTION = False

# Optional custom ingestion path. Keep None to use params.yaml app.data_dir.
INGEST_SOURCE_PATH: str | None = None


def question() -> str:
    """Edit this function and return the question you want to ask."""
    return "What is risk assessment?"


def main() -> None:
    settings = get_settings()
    app = create_rag_app()

    if INGEST_BEFORE_QUESTION:
        source = INGEST_SOURCE_PATH or settings.app.data_dir
        app.ingest(source)

    query = question().strip()
    if not query:
        raise ValueError("question() returned an empty string. Add a valid question in main.py.")

    result = app.answer(query)
    print("\n=== Final Answer Summary ===")
    print(f"English: {result.get('english', '').strip()}")
    print(f"Hindi: {result.get('hindi', '').strip()}")


if __name__ == "__main__":
    main()
