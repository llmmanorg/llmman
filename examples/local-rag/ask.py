import os
import argparse
from pathlib import Path

import numpy as np
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_URL = os.getenv(
    "LLMMAN_BASE_URL",
    "http://127.0.0.1:17434/v1",
)
API_KEY = os.getenv("LLMMAN_API_KEY", "unused")


def main():
    parser = argparse.ArgumentParser(description="Local document RAG")
    parser.add_argument("--docs", required=True)
    parser.add_argument("--min-score", type=float, default=0.55)
    parser.add_argument("question")
    args = parser.parse_args()

    docs_dir = Path(args.docs)
    files = sorted(
        p for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".md", ".txt")
    )

    if not files:
        raise SystemExit("No .md or .txt documents found.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700, chunk_overlap=100
    )

    chunks = []
    for file in files:
        content = file.read_text(encoding="utf-8")
        for piece in splitter.split_text(content):
            chunks.append((str(file.relative_to(docs_dir)), piece))

    if not chunks:
        raise SystemExit("Documents are empty.")

    embeddings = OpenAIEmbeddings(
        model=os.getenv(
            "LLMMAN_EMBEDDING_MODEL",
            "docker.io/ai/embeddinggemma:latest",
        ),
        base_url=BASE_URL,
        api_key=API_KEY,
        check_embedding_ctx_length=False,
        chunk_size=16,
    )

    vectors = np.array(
        embeddings.embed_documents([chunk for _, chunk in chunks])
    )
    query = np.array(embeddings.embed_query(args.question))

    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    scores = (vectors @ query) / np.maximum(norms, 1e-10)

    top = [
        i for i in np.argsort(scores)[::-1][:4]
        if scores[i] >= args.min_score
    ]

    if not top:
        print("I don't know. No sufficiently relevant documents found.")
        return

    context = "\n\n".join(
        f"Source: {chunks[i][0]}\n{chunks[i][1]}" for i in top
    )

    llm = ChatOpenAI(
        model=os.getenv(
            "LLMMAN_MODEL", "docker.io/ai/qwen3.5:0.8b"
        ),
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0,
        max_tokens=512,
        reasoning_effort="none",
    )

    reply = llm.invoke([
        (
            "system",
            "Answer only from the supplied context. "
            "If the answer is not present, say you don't know.",
        ),
        ("human", f"Context:\n{context}\n\nQuestion: {args.question}"),
    ])

    print(reply.content)
    print("\nSources:")
    for filename in dict.fromkeys(chunks[i][0] for i in top):
        print("-", filename)


if __name__ == "__main__":
    main()
