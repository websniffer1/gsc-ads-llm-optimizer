from sentence_transformers import SentenceTransformer
import pandas as pd
from data_extract import fetch_data
import numpy as np
from pathlib import Path

# Ensure the output folder exists
Path("output").mkdir(parents=True, exist_ok=True)


# Load joined GSC + Ads data
df = fetch_data("SELECT NORMALIZED_QUERY, DATE FROM CORE.SANDBOX.JOINED_GSC_ADS")
df = df.dropna(subset=["NORMALIZED_QUERY"]).drop_duplicates()
df.columns = [col.lower() for col in df.columns]  # normalize all column names

# Load pre-trained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
queries = df["normalized_query"].tolist()
embeddings = model.encode(queries, show_progress_bar=True)

# Attach embeddings back to DataFrame
df["embedding"] = embeddings.tolist()

# Optional: Split into columns if needed (for Snowflake upload)
embedding_df = pd.DataFrame(embeddings, columns=[f"emb_{i}" for i in range(len(embeddings[0]))])
df_with_embeddings = pd.concat([df[["normalized_query", "date"]].reset_index(drop=True), embedding_df], axis=1)

# Preview
print(df_with_embeddings.head())

# Optional: Save to file or upload to Snowflake
df_with_embeddings.to_parquet("output/query_embeddings.parquet", index=False)
