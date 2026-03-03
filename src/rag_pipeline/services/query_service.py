from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from rag_pipeline.logging.logger import get_logger


class QueryService:
    """LCEL query workflow with English->Hinglish outputs."""

    def __init__(self, retriever, llm, top_k: int = 5, visible_top_chunks: int = 3) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.visible_top_chunks = visible_top_chunks
        self.logger = get_logger(self.__class__.__name__)
        self.answer_prompt = ChatPromptTemplate.from_template(
            "You are a helpful RAG assistant.\n"
            "Use only the following retrieved context to answer the user question.\n"
            "If context is insufficient, clearly say so.\n\n"
            "Retrieved Context:\n{context}\n\n"
            "User Question:\n{question}\n\n"
            "Answer in English."
        )
        self.hinglish_prompt = ChatPromptTemplate.from_template(
            "Convert this English answer to Hindi while keeping meaning intact.\n\n"
            "English Answer:\n{english_answer}"
        )

        self.english_chain = (
            {
                "question": RunnablePassthrough(),
                "context": RunnableLambda(self._retrieve_with_visibility) | RunnableLambda(self._format_docs),
            }
            | self.answer_prompt
            | self.llm
        )
        self.hinglish_chain = self.hinglish_prompt | self.llm

    def run(self, query: str) -> dict[str, str]:
        self.logger.info("Retrieving context for query")
        print("\n=== English Answer ===")
        english = self._to_text(self.english_chain.invoke(query))
        print(english)
        print("\n=== Hindi Answer ===")
        hindi = self._to_text(self.hinglish_chain.invoke({"english_answer": english}))
        print(hindi)
        return {"english": english, "hindi": hindi}

    @staticmethod
    def _to_text(value) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()

        content = getattr(value, "content", None)
        if content is not None:
            parsed = QueryService._content_to_text(content)
            if parsed:
                return parsed

        text_attr = getattr(value, "text", None)
        if isinstance(text_attr, str) and text_attr.strip():
            return text_attr.strip()

        fallback = str(value).strip()
        return fallback

    @staticmethod
    def _content_to_text(content) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    if item.strip():
                        parts.append(item.strip())
                    continue
                if isinstance(item, dict):
                    for key in ("text", "content", "answer"):
                        value = item.get(key)
                        if isinstance(value, str) and value.strip():
                            parts.append(value.strip())
                            break
            return "\n".join(parts).strip()
        return ""

    def _retrieve_with_visibility(self, query: str):
        docs = self.retriever.invoke(query)
        self.logger.info("Retrieved %d chunks", len(docs))
        print(f"\n=== Top Retrieved Chunks ({self.visible_top_chunks} of {self.top_k}) ===")
        for idx, doc in enumerate(docs[: self.visible_top_chunks], start=1):
            source = doc.metadata.get("source", "unknown")
            preview = doc.page_content.replace("\n", " ").strip()[:220]
            print(f"[{idx}] source={source} | preview={preview}")
        return docs

    @staticmethod
    def _format_docs(docs) -> str:
        blocks: list[str] = []
        for idx, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            content = doc.page_content.strip()
            blocks.append(f"[Chunk {idx} | source={source}]\n{content}")
        return "\n\n".join(blocks)
