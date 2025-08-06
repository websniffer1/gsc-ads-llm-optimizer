import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.embeddings import HuggingFaceEmbeddings
import os

# --- Paths ---
embedding_file = Path("output/query_embeddings_with_source.parquet")
faiss_index_path = Path("output/faiss_index")

# --- Load Embedding Model ---
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

def build_vector_store():
    """Build the vector store from scratch"""
    print("Loading embeddings...")
    df = pd.read_parquet(embedding_file)
    embedding_cols = [col for col in df.columns if col.startswith("emb_")]

    print(f"Loaded {len(df)} rows.")

    # --- Build LangChain Documents ---
    print("Creating LangChain documents...")

    documents = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Building documents"):
        metadata = {
            "normalized_query": row["normalized_query"],
            "date": row["date"].strftime("%Y-%m-%d") if not pd.isna(row["date"]) else None,
            "source": row["source"],
            "brand_code": row["brand_code"]
        }
        documents.append(Document(page_content=row["normalized_query"], metadata=metadata))

    # --- Build Vector Store ---
    print("Indexing documents into FAISS vector store...")
    vector_store = FAISS.from_documents(documents, embedding_model)

    # --- Save Vector Store ---
    faiss_index_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(faiss_index_path))

    print(f"Vector store saved to {faiss_index_path}")
    return vector_store

def load_vector_store():
    """Load existing vector store for retrieval"""
    if not faiss_index_path.exists():
        print(f"Vector store not found at {faiss_index_path}")
        return None
    
    try:
        print("Loading existing vector store...")
        return FAISS.load_local(
            str(faiss_index_path), 
            embedding_model, 
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        print(f"Error loading vector store: {e}")
        return None

def find_similar_queries(query, k=5, brand_filter=None, source_filter=None):
    """Find similar historical queries"""
    vector_store = load_vector_store()
    if not vector_store:
        return []
    
    # Build filter dict
    filter_dict = {}
    if brand_filter:
        filter_dict["brand_code"] = brand_filter
    if source_filter:
        filter_dict["source"] = source_filter
    
    try:
        if filter_dict:
            return vector_store.similarity_search(query, k=k, filter=filter_dict)
        return vector_store.similarity_search(query, k=k)
    except Exception as e:
        print(f"Error in similarity search: {e}")
        return []

def get_historical_context(queries, k=3):
    """Get historical context for multiple queries"""
    all_similar = []
    for query in queries[:5]:  # Limit to first 5 queries
        similar = find_similar_queries(query, k=k)
        all_similar.extend(similar)
    
    # Deduplicate and format
    seen = set()
    unique_similar = []
    for doc in all_similar:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            unique_similar.append({
                'query': doc.page_content,
                'brand': doc.metadata.get('brand_code', 'unknown'),
                'date': doc.metadata.get('date', 'unknown'),
                'source': doc.metadata.get('source', 'unknown')
            })
    
    return unique_similar[:k*2]  # Return top k*2 unique results

# --- Main execution ---
if __name__ == "__main__":
    # Only build if it doesn't exist or if forced
    import sys
    
    if "--rebuild" in sys.argv or not faiss_index_path.exists():
        print("Building vector store...")
        build_vector_store()
    else:
        print(f"Vector store already exists at {faiss_index_path}")
        print("Use 'python vector_store.py --rebuild' to force rebuild")