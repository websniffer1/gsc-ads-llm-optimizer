from sentence_transformers import SentenceTransformer
import pandas as pd
from data_extract import fetch_data  
import numpy as np
from pathlib import Path
import os 

# Ensure the output folder exists
output_dir = Path("output")
output_dir.mkdir(parents=True, exist_ok=True)

# --- Configuration ---
# Choose your embedding model. See recommendations below.
# model_name = "all-MiniLM-L6-v2" # Your current model - good general purpose, very fast.
# model_name = "BAAI/bge-small-en-v1.5" # Excellent for retrieval, good balance of size/performance.
# model_name = "intfloat/e5-base-v2" # Another strong open-source option for retrieval.
# model_name = "sentence-transformers/multi-qa-mpnet-base-dot-v1" # Specifically trained for QA/retrieval.
# model_name = "VoyageAI/voyage-lite-02-instruct" # Highly performant but typically API-based.
# model_name = "Salesforce/SFR-Embedding-2_R" # Another top-tier open-source model.

# For this example, let's try a common, stronger open-source alternative for retrieval:
model_name = "BAAI/bge-small-en-v1.5" 
# Or if you want to push for better accuracy and are okay with a slightly larger model:
# model_name = "Salesforce/SFR-Embedding-2_R" 

# If using an API-based model (e.g., OpenAI, Cohere, VoyageAI), you'd typically load it differently
# For example, with OpenAI:
# from openai import OpenAI
# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) # Ensure OPENAI_API_KEY is set in your environment
# model_name_openai = "text-embedding-3-small" # or "text-embedding-3-large"

# --- Data Loading ---
print("Fetching data...")
query = """
    SELECT normalized_query, date, source, brand_code
    FROM core.sandbox.joined_gsc_ads
    WHERE normalized_query IS NOT NULL
"""
df = fetch_data(query)
df.columns = [col.lower() for col in df.columns]  # normalize column names
print(f"Loaded {len(df)} rows from Snowflake.")

# --- Deduplicate by normalized_query + source + brand_code ---
df = df.dropna(subset=["normalized_query", "source", "brand_code"])
df = df.drop_duplicates(subset=["normalized_query", "source", "brand_code"]).reset_index(drop=True)
print(f"{len(df)} unique (query, source, brand) rows after deduplication.")

# --- Load Embedding Model ---
print(f"Loading embedding model: {model_name}")
try:
    model = SentenceTransformer(model_name)
except Exception as e:
    print(f"Error loading model {model_name}: {e}")
    model_name = "all-MiniLM-L6-v2"
    model = SentenceTransformer(model_name)
    print(f"Fallback model loaded: {model_name}")

# --- Generate Embeddings ---
queries = df["normalized_query"].tolist()
if "bge-" in model_name.lower():
    queries = ["Represent this sentence for searching: " + q for q in queries]

print(f"Generating embeddings for {len(queries)} queries...")
embeddings = model.encode(queries, show_progress_bar=True, normalize_embeddings=True)

# --- Build Embedding DataFrame ---
embedding_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
embedding_df = pd.DataFrame(embeddings, columns=embedding_cols)

# Final output with metadata
df_with_embeddings = pd.concat([
    df[["normalized_query", "date", "source", "brand_code"]].reset_index(drop=True),
    embedding_df
], axis=1)

# Save to Parquet
output_path = output_dir / "query_embeddings_with_source.parquet"
print(f"\nSaving embeddings to {output_path}...")
df_with_embeddings.to_parquet(output_path, index=False)
print("Embeddings script completed successfully!")
