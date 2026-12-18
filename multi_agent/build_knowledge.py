
from vector_store import build_knowledge_base

if __name__ == "__main__":
    count = build_knowledge_base()
    print(f"Knowledge base created successfully!")
    print(f"Total document chunks indexed: {count}")
