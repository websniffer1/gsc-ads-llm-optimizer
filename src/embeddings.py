import logging
import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from datetime import datetime, timedelta
from .data_extract import fetch_data, get_snowflake_connection

logger = logging.getLogger(__name__)

def generate_embeddings(
    output_dir: Path,
    conn,  # Pass the connection object from the main pipeline
    model_name: str = "BAAI/bge-small-en-v1.5",
    queries_from_df: pd.DataFrame = None,
    args=None, # For dynamic filtering
) -> Path | None:
    """
    Generates embeddings for queries and saves the result to a Parquet file.

    Args:
        output_dir: The directory to save the output file.
        conn: The active Snowflake connection object.
        model_name: The name of the embedding model to use.
        queries_from_df: An optional DataFrame to use instead of fetching from Snowflake.
        args: A namespace object from argparse to apply filters.

    Returns:
        The path to the saved Parquet file, or None if an error occurs.
    """
    if queries_from_df is not None:
        df = queries_from_df.copy()
        logger.info(f"Using {len(df)} rows from provided DataFrame.")
    else:
        logger.info("Fetching data from Snowflake...")
        
        # Build dynamic query based on args
        if args is None:
            # Fallback for standalone test
            cutoff_date = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
            where_clauses = [f'normalized_query IS NOT NULL', f'DATE >= \'{cutoff_date}\'']
            query_str = "SELECT normalized_query, date, source, brand_code FROM core.sandbox.joined_gsc_ads WHERE " + " AND ".join(where_clauses)
        else:
            cutoff_date = (datetime.now() - timedelta(days=args.since_days)).strftime("%Y-%m-%d")
            where_clauses = [f'normalized_query IS NOT NULL', f'"{args.date_col}" >= \'{cutoff_date}\'']
            if args.brands:
                where_clauses.append(f"brand_code IN ({', '.join([repr(b) for b in args.brands])})")
            if args.sources:
                where_clauses.append(f"source IN ({', '.join([repr(s) for s in args.sources])})")
            query_str = "SELECT normalized_query, date, source, brand_code FROM core.sandbox.joined_gsc_ads WHERE " + " AND ".join(where_clauses)

        df = fetch_data(conn, query_str)
        if df.empty:
            logger.warning("No data loaded for embeddings.")
            return None
        df.columns = [col.lower() for col in df.columns]

    # Deduplicate before embedding to save computation
    df = df.dropna(subset=["normalized_query", "source", "brand_code"])
    df = df.drop_duplicates(subset=["normalized_query", "source", "brand_code"]).reset_index(drop=True)
    logger.info(f"{len(df)} unique (query, source, brand) rows after deduplication.")

    try:
        model = SentenceTransformer(model_name)
    except Exception as e:
        logger.error(f"Error loading model {model_name}: {e}. Falling back.")
        model_name = "all-MiniLM-L6-v2"
        model = SentenceTransformer(model_name)
        logger.info(f"Fallback model loaded: {model_name}")

    queries = df["normalized_query"].tolist()
    if "bge-" in model_name.lower():
        queries = ["Represent this sentence for searching: " + q for q in queries]

    logger.info(f"Generating embeddings for {len(queries)} queries...")
    embeddings = model.encode(queries, show_progress_bar=True, normalize_embeddings=True)

    embedding_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    embedding_df = pd.DataFrame(embeddings, columns=embedding_cols)

    df_with_embeddings = pd.concat([
        df[["normalized_query", "date", "source", "brand_code"]],
        embedding_df
    ], axis=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "query_embeddings.parquet"
    df_with_embeddings.to_parquet(output_path, index=False)
    logger.info(f"Embeddings saved to {output_path}")

    return output_path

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

    # In a real pipeline, the connection would be opened once and passed to all modules.
    conn = get_snowflake_connection()
    if conn:
        try:
            output_path = generate_embeddings(Path("output"), conn, args=mock_args)
            if output_path:
                logger.info("Standalone test successful.")
                test_df = pd.read_parquet(output_path)
                logger.info(f"Sample of generated embeddings:\n{test_df.head()}")
        finally:
            conn.close()
    else:
        logger.error("Standalone test failed: could not establish Snowflake connection.")