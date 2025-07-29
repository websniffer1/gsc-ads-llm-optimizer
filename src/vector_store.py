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

# --- Load Data ---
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

# --- Load Embedding Model ---
print("Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# --- Build Vector Store ---
print("Indexing documents into FAISS vector store...")
vector_store = FAISS.from_documents(documents, embedding_model)

# --- Save Vector Store ---
faiss_index_path.mkdir(parents=True, exist_ok=True)
vector_store.save_local(str(faiss_index_path))

print(f"Vector store saved to {faiss_index_path}")
