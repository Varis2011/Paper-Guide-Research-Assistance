import asyncio
import argparse
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.documents import Document

from research_assistant.config import Settings
from research_assistant.embeddings import create_embeddings
from research_assistant.engine import ResearchEngine
from research_assistant.models import create_chat_model
from research_assistant.loaders import load_text_file


async def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about a UTF-8 text document.")
    parser.add_argument("--file", help="Optional .txt file; otherwise use sample evidence.")
    parser.add_argument("--question", default="What is retrieval-augmented generation, and does it guarantee factual correctness?")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("--question must not be blank")
    loaded_documents = list(load_text_file(args.file)) if args.file else None
    settings = Settings()

    embeddings = create_embeddings(settings)
    chat_model = create_chat_model(settings)

    vector_store = Chroma(
        collection_name=f"research_demo_{uuid4().hex}",
        embedding_function=embeddings,
    )

    try:
        engine = ResearchEngine(
            settings=settings,
            vector_store=vector_store,
            chat_model=chat_model,
        )

        documents = loaded_documents if loaded_documents is not None else [
            Document(
                page_content=(
                    "Retrieval-augmented generation retrieves relevant "
                    "passages from an external collection and supplies "
                    "them to a language model as context for answering "
                    "a question. Retrieval does not guarantee that the "
                    "generated answer is factually correct."
                ),
                metadata={"source": "demo-notes"},
            )
        ]

        stored_count = await engine.ingest(documents)
        print(f"Indexed {stored_count} passages.")

        result = await engine.ask(args.question)

        print("\nAnswer:")
        print(result["answer"])

        print("\nRetrieved sources:")
        for index, document in enumerate(
            result["documents"],
            start=1,
        ):
            source = document.metadata.get("source", "unknown")
            print(f"[{index}] {source}")
    finally:
        vector_store.delete_collection()


if __name__ == "__main__":
    asyncio.run(main())
