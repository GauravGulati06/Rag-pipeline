# Production RAG (LangChain + LCEL + Chroma)

This project now uses LangChain as the parent framework with:
- `DirectoryLoader` + `UnstructuredPDFLoader` for PDF ingestion
- automatic fallback to `PyPDFLoader` if `unstructured_inference` is unavailable
- `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=100`)
- Local embedding model: `sentence-transformers/all-mpnet-base-v2`
- Chroma vector store with similarity search (`k=5`)
- LCEL chains with `StrOutputParser`
- Non-streaming response output for stable terminal rendering
- Two outputs per query:
1. English answer (generated from retrieved context)
2. Hinglish answer (model-based conversion of English answer)

During retrieval, the top `3` chunks out of retrieved `5` are printed to terminal.

## Project Structure

```text
.
|-- artifacts/
|   `-- data/
|-- params.yaml
|-- main.py
`-- src/rag_pipeline/
    |-- bootstrap.py
    |-- config/settings.py
    |-- logging/logger.py
    |-- core/pipeline.py
    |-- services/ingestion_service.py
    |-- services/query_service.py
    `-- vectorstores/chroma_store.py
```

## Configuration

Edit [params.yaml](./params.yaml) for:
- Ollama model (`qwen3.5:4b`)
- embedding model (`all-mpnet-base-v2`)
- retrieval settings (`top_k=5`, `visible_top_chunks=3`)
- chunking settings (`500/100`)

## Run Steps

1. Install dependencies:
```bash
uv sync
```

2. Start Ollama (separate terminal):
```bash
ollama serve
```

3. Pull model once (if needed):
```bash
ollama pull qwen3.5:4b
```

4. Open [main.py](./main.py) and edit:
- `question()` with your query text
- `INGEST_BEFORE_QUESTION = True` if you want to ingest before asking

5. Run:
```bash
uv run python main.py
```

## What You Will See

- Retrieval section showing top 3 chunks (preview + source)
- English answer
- Hinglish converted answer
