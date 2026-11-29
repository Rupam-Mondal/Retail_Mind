from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_project_root():
    return Path(__file__).resolve().parents[1]


def load_knowledge_base(vector_store_dir=None, embedding_model=EMBEDDING_MODEL, device="cpu"):
    project_root = get_project_root()
    store_path = Path(vector_store_dir) if vector_store_dir else project_root / "models" / "vector_store" / "retailmind_faiss"
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True}
    )
    return FAISS.load_local(
        str(store_path),
        embeddings,
        allow_dangerous_deserialization=True
    )


def search_knowledge_base(query, vector_store=None, k=5, vector_store_dir=None):
    store = vector_store if vector_store is not None else load_knowledge_base(vector_store_dir)
    matches = store.similarity_search_with_score(query, k=k)
    results = []
    for document, distance in matches:
        results.append({
            "text": document.page_content,
            "metadata": document.metadata,
            "distance": float(distance)
        })
    return results
