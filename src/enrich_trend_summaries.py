import pandas as pd
from pathlib import Path
from tqdm import tqdm
from llm_utils import analyze_trends

# Load trend summaries
input_path = Path("output/trend_summaries.parquet")
df = pd.read_parquet(input_path)

# Prepare for enrichment
enriched_rows = []

tqdm.pandas(desc="Enriching summaries")

for row in tqdm(df.to_dict(orient="records"), desc="Processing summaries"):
    summary = row["summary"]
    prompt = f"""
You are a marketing assistant. Given this trend summary, extract two things:

1. A list of 1–3 high-level *search intent tags* that describe the dominant user motivations (e.g., "product research", "purchase intent", "brand loyalty", "comparison shopping", etc).
2. A *priority score from 1 to 5* (5 = very urgent, 1 = not important) based on whether this trend suggests a high-value marketing opportunity.

Respond in this JSON format:

{{
  "intent_tags": ["..."],
  "priority_score": ...
}}

Trend Summary:
\"\"\"
{summary}
\"\"\"
"""

    try:
        response = analyze_trends(prompt)
        parsed = eval(response) if isinstance(response, str) else response  # If valid JSON string
    except Exception as e:
        print(f"[WARNING] Failed to enrich summary for cluster {row['cluster_id']}: {e}")
        parsed = {"intent_tags": [], "priority_score": None}

    row.update({
        "intent_tags": parsed.get("intent_tags", []),
        "priority_score": parsed.get("priority_score", None)
    })
    enriched_rows.append(row)

# Save enriched output
output_dir = Path("output")
output_parquet = output_dir / "enriched_trend_summaries.parquet"
output_csv = output_dir / "enriched_trend_summaries.csv"

enriched_df = pd.DataFrame(enriched_rows)
enriched_df.to_parquet(output_parquet, index=False)
enriched_df.to_csv(output_csv, index=False)

print(f"Saved enriched summaries to:\n- {output_parquet}\n- {output_csv}")
