import pandas as pd
from datetime import datetime
import os
from tqdm import tqdm
from pathlib import Path
from llm_utils import analyze_trends

def enrich_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Add intent tags, priority score, and normalized query to each trend summary."""

    if "summary" not in df.columns:
        raise ValueError("Missing 'summary' column in trend summary dataframe.")

    enriched_rows = []
    tqdm.pandas(desc="Enriching summaries")

    for row in tqdm(df.to_dict(orient="records"), desc="Processing summaries"):
        summary = row["summary"]

        # Generate normalized_query from the summary or queries
        # Option 1: Use the summary as a base for normalized query
        normalized_query = summary[:100] if summary else "default query"
        
        # Option 2: If you have a 'queries' column with actual queries
        if "queries" in row and row["queries"]:
            # Extract a representative query from the queries list/string
            if isinstance(row["queries"], list) and len(row["queries"]) > 0:
                # Use the first query as the normalized query
                normalized_query = str(row["queries"][0]).strip().lower()
            elif isinstance(row["queries"], str):
                # If it's a comma-separated string, take the first one
                queries_list = [q.strip() for q in row["queries"].split(",") if q.strip()]
                if queries_list:
                    normalized_query = queries_list[0].lower()

        prompt = f"""
You are a marketing assistant. Given this trend summary, extract three things:

1. A **normalized search query** that best represents this cluster (a short, clean query that captures the main intent)
2. A list of 1–3 high-level *search intent tags* that describe the dominant user motivations (e.g., "product research", "purchase intent", "brand loyalty", "comparison shopping", etc).
3. A *priority score from 1 to 5* (5 = very urgent, 1 = not important) based on whether this trend suggests a high-value marketing opportunity.

Respond in this JSON format:

{{
  "normalized_query": "...",
  "intent_tags": ["..."],
  "priority_score": ...
}}

Trend Summary:
\"\"\"{summary}\"\"\"
""".strip()

        try:
            response = analyze_trends(prompt)
            parsed = eval(response) if isinstance(response, str) else response
            
            # Use the LLM's normalized query if available
            if parsed.get("normalized_query"):
                normalized_query = parsed["normalized_query"]
        except Exception as e:
            print(f"[WARNING] Failed to enrich summary for cluster {row.get('cluster_id')}: {e}")
            parsed = {"intent_tags": [], "priority_score": None}

        row.update({
            "cluster_id": row.get("cluster_id"),
            "brand_code": row.get("brand_code"),
            "source": row.get("source"),
            "normalized_query": normalized_query,  # Now this has a value!
            "intent_tags": parsed.get("intent_tags", []),
            "priority_score": parsed.get("priority_score", None)
        })
        enriched_rows.append(row)

    result_df = pd.DataFrame(enriched_rows)

    # --- Safe Save Logic ---
    Path("output").mkdir(exist_ok=True)
    parquet_path = "output/enriched_trend_summaries.parquet"
    csv_path = "output/enriched_trend_summaries.csv"

    try:
        if os.path.exists(parquet_path):
            os.remove(parquet_path)
        result_df.to_parquet(parquet_path, index=False)

        if os.path.exists(csv_path):
            os.remove(csv_path)
        result_df.to_csv(csv_path, index=False)

    except Exception as e:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_parquet = f"output/enriched_trend_summaries_{timestamp}.parquet"
        fallback_csv = f"output/enriched_trend_summaries_{timestamp}.csv"
        print(f"[WARNING] Error saving enriched summaries. Saving with timestamp:\n{fallback_parquet}\n{fallback_csv}")
        result_df.to_parquet(fallback_parquet, index=False)
        result_df.to_csv(fallback_csv, index=False)

    return result_df