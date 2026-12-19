
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_FILE = ROOT / "knowledge_base" / "student_support.txt"


def search_knowledge(query, top_k=4):
    if not KNOWLEDGE_FILE.exists():
        raise FileNotFoundError(
            f"Knowledge file not found: {KNOWLEDGE_FILE}"
        )

    content = KNOWLEDGE_FILE.read_text(encoding="utf-8")

    chunks = [
        chunk.strip()
        for chunk in re.split(r"\n\s*\n", content)
        if chunk.strip()
    ]

    if not chunks:
        raise ValueError("Knowledge base text file is empty.")

    query_words = set(
        re.findall(r"\w+", query.lower())
    )

    scored_docs = []

    for chunk in chunks:
        chunk_words = set(
            re.findall(r"\w+", chunk.lower())
        )

        score = len(query_words.intersection(chunk_words))

        scored_docs.append({
            "source": "student_support.txt",
            "text": chunk,
            "score": score
        })

    scored_docs.sort(
        key=lambda doc: doc["score"],
        reverse=True
    )

    return [
        {
            "source": doc["source"],
            "text": doc["text"]
        }
        for doc in scored_docs[:top_k]
    ]


def build_knowledge_base():
    if not KNOWLEDGE_FILE.exists():
        raise FileNotFoundError(
            f"Knowledge file not found: {KNOWLEDGE_FILE}"
        )

    return search_knowledge(
        "attendance academic performance backlogs mentoring",
        top_k=4
    )
