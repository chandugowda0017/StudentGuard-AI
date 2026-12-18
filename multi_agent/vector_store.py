
import chromadb
import requests
from pathlib import Path

# Local Ollama embedding model
EMBED_MODEL = "nomic-embed-text"

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "knowledge_base"
DB_DIR = BASE_DIR / "chroma_db"

# Persistent vector database
client = chromadb.PersistentClient(path=str(DB_DIR))

collection = client.get_or_create_collection(
    name="student_support_knowledge"
)


def get_embedding(text):
    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": text
        },
        timeout=60
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def build_knowledge_base():
    documents = list(DOCS_DIR.glob("*.txt"))

    if not documents:
        raise FileNotFoundError("No .txt documents found in knowledge_base")

    ids = []
    texts = []
    embeddings = []
    metadatas = []

    for file in documents:
        content = file.read_text(encoding="utf-8")

        # Split document into manageable chunks
        chunks = [
            content[i:i + 700]
            for i in range(0, len(content), 600)
        ]

        for index, chunk in enumerate(chunks):
            doc_id = f"{file.stem}_{index}"

            ids.append(doc_id)
            texts.append(chunk)
            embeddings.append(get_embedding(chunk))
            metadatas.append({
                "source": file.name,
                "chunk": index
            })

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(texts)


def search_knowledge(query, top_k=3):
    if collection.count() == 0:
        raise ValueError("Knowledge base is empty. Build it first.")

    results = collection.query(
        query_embeddings=[get_embedding(query)],
        n_results=min(top_k, collection.count())
    )

    return [
        {
            "text": doc,
            "source": metadata["source"],
            "chunk": metadata["chunk"]
        }
        for doc, metadata in zip(
            results["documents"][0],
            results["metadatas"][0]
        )
    ]
