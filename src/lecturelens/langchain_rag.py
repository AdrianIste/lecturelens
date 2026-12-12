"""LectureLens rewritten with LangChain, to compare with the hand-written pipeline."""

import argparse
import json
import os

from dotenv import load_dotenv
from langchain_core.documents import Document

from lecturelens.chunking import CHUNKS_PATH
from lecturelens.embeddings import MODEL_NAME
from lecturelens.generation import (
    MAX_TOKENS,
    MODEL,
    SYSTEM_PROMPT,
    TEMPERATURE,
    build_user_prompt,
    citation,
)
from lecturelens.reranking import N_CANDIDATES, RERANKER_NAME

COLLECTION_NAME = "lecturelens_chunks"


def chunk_to_document(chunk: dict) -> Document:
    """A chunk as a LangChain Document: the text, with its lecture and times as metadata."""
    return Document(
        page_content=chunk["text"],
        metadata={"lecture": chunk["lecture"], "start": chunk["start"], "end": chunk["end"]},
    )


def document_to_passage(document: Document) -> dict:
    """A LangChain Document back as a passage, like the ones search() returns."""
    return {
        "text": document.page_content,
        "lecture": document.metadata["lecture"],
        "start": document.metadata["start"],
        "end": document.metadata["end"],
    }


def langchain_connection() -> str:
    """DATABASE_URL with the driver name LangChain expects (postgresql+psycopg://)."""
    load_dotenv()
    url = os.environ["DATABASE_URL"]
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def load_vector_store(pre_delete: bool = False):
    """The LangChain vector store, in the same database, with the same embedding model."""
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_postgres import PGVector

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=langchain_connection(),
        use_jsonb=True,
        pre_delete_collection=pre_delete,
    )


def index() -> None:
    """Embed all the chunks with LangChain and store them in its own tables."""
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    documents = [chunk_to_document(chunk) for chunk in chunks]
    vector_store = load_vector_store(pre_delete=True)
    vector_store.add_documents(documents, ids=[str(i) for i in range(len(documents))])
    print(f"Indexed {len(documents)} chunks in the LangChain collection {COLLECTION_NAME}")


def load_retriever(k: int = 5):
    """LangChain retriever: the N_CANDIDATES closest chunks, reranked, then the k best."""
    from langchain_classic.retrievers.contextual_compression import (
        ContextualCompressionRetriever,
    )
    from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder

    base_retriever = load_vector_store().as_retriever(search_kwargs={"k": N_CANDIDATES})
    cross_encoder = HuggingFaceCrossEncoder(
        model_name=RERANKER_NAME, model_kwargs={"device": "cuda"}
    )
    reranker = CrossEncoderReranker(model=cross_encoder, top_n=k)
    return ContextualCompressionRetriever(base_compressor=reranker, base_retriever=base_retriever)


def langchain_retrieve(retriever, question: str) -> list[dict]:
    """Search with the LangChain retriever, and return passages like retrieve() does."""
    documents = retriever.invoke(question)
    return [document_to_passage(document) for document in documents]


def build_chain():
    """LangChain chain: fill the messages, ask Mistral, and keep the text of its answer."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_mistralai import ChatMistralAI

    load_dotenv()
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{user_prompt}")]
    )
    model = ChatMistralAI(model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    return prompt | model | StrOutputParser()


def langchain_answer(retriever, chain, question: str) -> tuple[str, list[dict]]:
    """Answer a question with LangChain. Return the answer and the passages it is based on."""
    passages = langchain_retrieve(retriever, question)
    answer = chain.invoke({"user_prompt": build_user_prompt(question, passages)})
    return answer, passages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["index", "ask"], help="what to do")
    parser.add_argument("question", nargs="?", help="the question, for the ask command")
    args = parser.parse_args()

    if args.command == "index":
        index()
    elif args.command == "ask":
        if not args.question:
            parser.error("the ask command needs a question")
        retriever = load_retriever()
        chain = build_chain()
        answer, passages = langchain_answer(retriever, chain, args.question)
        print(answer)
        print("\nSources:")
        for passage in passages:
            print(f"  {citation(passage)}")


if __name__ == "__main__":
    main()
