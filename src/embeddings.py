import logging
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from datetime import datetime, timedelta
from typing import Optional

from .data_extract import fetch_data, get_snowflake_connection

logger = logging.getLogger(__name__)

def _fetch_queries(conn, args) -> pd.DataFrame:
    # Build dynamic query based on args
    if args is None:
        cutoff_date = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
        where_clauses = [f"normalized_query IS NOT NULL", f"DATE >= '{cutoff_date}'"]
        query_str = (
            "SELECT normalized_query, date, source, brand_code "
            "FROM core.sandbox.joined_gsc_ads WHERE " + " AND ".join(where_clauses)
        )
    else:
        cutoff_date = (datetime.now() - timedelta(days=args.since_days)).strftime("%Y-%m-%d")
        where_clauses = [f"normalized_query IS NOT NULL", f"\"{args.date_col}\" >= '{cutoff_date}'"]
        if getattr(args, "brands", None):
            where_clauses.append("brand_code IN (" + ", ".join([repr(b) for b in args.brands]) + ")")
        if getattr(args, "sources", None):
            where_clauses.append("source IN (" + ", ".join([repr(s) for s in args.sources]) + ")")
        query_str = (
            "SELECT normalized_query, date, source, brand_code "
            "FROM core.sandbox.joined_gsc_ads WHERE " + " AND ".join(where_clauses)
        )

    df = fetch_data(conn, query_str)
    if df.empty:
        logger.warning("No data loaded for embeddings.")
    df.columns = [col.lower() for col in df.columns]
    return df


def generate_embeddings(
    output_dir: Path,
    conn,  # active Snowflake connection
    model_name: str = "BAAI/bge-small-en-v1.5",
    queries_from_df: Optional[pd.DataFrame] = None,
    args=None,  # argparse namespace
    dest_uri_base: Optional[str] = None,   # when provided, write under s3://.../<run>/output/
) -> Optional[str]:
    """
    Generates embeddings for queries; returns the written path/URI (S3 or local).
    """
    # Load data
    if queries_from_df is not None:
        df = queries_from_df.copy()
        logger.info("Using %d rows from provided DataFrame.", len(df))
    else:
        logger.info("Fetching data from Snowflake for embeddings...")
        df = _fetch_queries(conn, args)
        if df.empty:
            return None

    # Deduplicate before embedding
    df = df.dropna(subset=["normalized_query", "source", "brand_code"])
    df = df.drop_duplicates(subset=["normalized_query", "source", "brand_code"]).reset_index(drop=True)
    logger.info("%d unique (query, source, brand) rows after deduplication.", len(df))

    # Load model
    try:
        model = SentenceTransformer(model_name)
    except Exception as e:
        logger.error("Error loading model %s: %s. Falling back to all-MiniLM-L6-v2", model_name, e)
        model_name = "all-MiniLM-L6-v2"
        model = SentenceTransformer(model_name)

    # Build inputs (BGE needs instruction prefix)
    queries = df["normalized_query"].tolist()
    if "bge-" in model_name.lower():
        queries = ["Represent this sentence for searching: " + q for q in queries]

    logger.info("Generating embeddings for %d queries...", len(queries))
    embeddings = model.encode(queries, show_progress_bar=True, normalize_embeddings=True)

    # Compose output frame
    embedding_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    embedding_df = pd.DataFrame(embeddings, columns=embedding_cols)

    df_out = pd.concat([
        df[["normalized_query", "date", "source", "brand_code"]],
        embedding_df
    ], axis=1)

    # Write to S3 or local
    if dest_uri_base:
        base = dest_uri_base.rstrip("/")
        emb_uri = f"{base}/output/query_embeddings.parquet"
        try:
            df_out.to_parquet(emb_uri, index=False)
            logger.info("Embeddings saved to %s", emb_uri)
            return emb_uri
        except Exception as e:
            logger.warning("Failed to write embeddings to S3 %s: %s; falling back to local.", emb_uri, e)

    # Local fallback / default
    output_dir.mkdir(parents=True, exist_ok=True)
    local_path = output_dir / "query_embeddings.parquet"
    df_out.to_parquet(local_path, index=False)
    logger.info("Embeddings saved locally to %s", local_path)
    return str(local_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger.info("Running embeddings.py in standalone test mode.")

    # Mock a simple argparse object for testing
    from argparse import Namespace
    mock_args = Namespace(
        since_days=90,
        date_col="DATE",
        brands=None,
        sources=None
    )

    conn = get_snowflake_connection()
    if conn:
        try:
            out = generate_embeddings(Path("output"), conn, args=mock_args)
            if out:
                logger.info("Standalone test wrote: %s", out)
                sample = pd.read_parquet(out)
                logger.info("Sample of generated embeddings:\n%s", sample.head())
        finally:
            try:
                conn.close()
            except Exception:
                pass
    else:
        logger.error("Standalone test failed: could not establish Snowflake connection.")
