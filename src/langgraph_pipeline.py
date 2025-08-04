from langgraph.graph import StateGraph, END
from typing import TypedDict

import logging
import pandas as pd
from clustering import cluster_queries
from llm_cluster_trend_analysis import summarize_trends
from performance import compute_performance
from enrich_trend_summaries import enrich_trends
from llm_generate_ads import generate_ads_for_clusters
from llm_utils import save_final_ads

from retry import retry
from pathlib import Path

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LangGraphPipeline")

# --- State Schema ---
class PipelineState(TypedDict, total=False):
    raw_data: object
    clustered: object
    trends: object
    performance: object
    enriched: object
    ads: object
    status: str

# --- Step 1: Load and Cluster Queries ---
def step_cluster(state):
    logger.info("Step 1: Loading query embeddings...")

    embed_path = Path("output/query_embeddings_with_source.parquet")
    if not embed_path.exists():
        raise FileNotFoundError(f"{embed_path} not found. Run `generate_embeddings.py` first.")

    df = pd.read_parquet(embed_path)
    assert any(col.startswith("emb_") for col in df.columns), "Expected embedding columns (e.g., 'emb_0') missing."

    clustered = cluster_queries(df)
    
    # SAVE THE CLUSTERED DATA for use in ad generation
    clustered.to_parquet("output/clustered_queries.parquet", index=False)
    logger.info(f"Saved {len(clustered)} clustered queries to output/clustered_queries.parquet")
    
    return {"clustered": clustered}

# --- Step 2: Summarize Trends ---
@retry(tries=3, delay=2, backoff=2)
def step_trend_summary(state: PipelineState) -> PipelineState:
    logger.info("Step 2: Generating trend summaries via LLM...")
    trend_df = summarize_trends(state["clustered"])
    return {"trends": trend_df}

# --- Step 3: Compute Performance Flags ---
def step_performance(state: PipelineState) -> PipelineState:
    logger.info("Step 3: Computing performance metrics...")
    perf_df = compute_performance()
    if perf_df is None:
        raise ValueError("compute_performance() returned None")
    return {"performance": perf_df}


# --- Step 4: Enrich Trend Summaries ---
@retry(tries=3, delay=2, backoff=2)
def step_enrich(state: PipelineState) -> PipelineState:
    logger.info("Step 4: Enriching summaries with priority tags and search intent...")
    enriched = enrich_trends(state["trends"])
    return {"enriched": enriched}

# --- Step 5: Generate Ads ---
@retry(tries=3, delay=2, backoff=2)
def step_generate_ads(state: PipelineState) -> PipelineState:
    logger.info("Step 5: Generating ad copy with LLM...")

    enriched = state["enriched"]
    performance = state["performance"]
    
    # Load the original clustered data to get all queries
    cluster_queries = None
    try:
        # Load clustered data
        clustered_df = pd.read_parquet("output/clustered_queries.parquet")
        logger.info(f"Loaded clustered data with {len(clustered_df)} queries")
        logger.info(f"Clustered data columns: {list(clustered_df.columns)}")
        
        # Find the query column - it might be named differently
        query_column = None
        possible_query_columns = ['query', 'normalized_query', 'search_query', 'keyword', 'queries']
        
        for col in possible_query_columns:
            if col in clustered_df.columns:
                query_column = col
                logger.info(f"Found query column: '{query_column}'")
                break
        
        if not query_column:
            # Look for any column that might contain queries
            for col in clustered_df.columns:
                if 'query' in col.lower() or 'keyword' in col.lower():
                    query_column = col
                    logger.info(f"Found potential query column: '{query_column}'")
                    break
        
        if query_column:
            # Create a mapping of cluster_id -> list of queries
            cluster_queries = clustered_df.groupby(['cluster_id', 'brand_code'])[query_column].apply(list).reset_index()
            cluster_queries.columns = ['cluster_id', 'brand_code', 'all_queries']
            logger.info(f"Created cluster queries mapping with {len(cluster_queries)} cluster-brand combinations")
        else:
            logger.warning(f"Could not find query column. Available columns: {list(clustered_df.columns)}")
            
    except FileNotFoundError:
        logger.warning("Could not find clustered queries file. Using only normalized queries.")
    except Exception as e:
        logger.error(f"Error loading clustered data: {e}")
    
    # Aggregate performance data
    performance_agg = performance.groupby(['cluster_id', 'brand_code', 'source']).agg({
        'ads_impressions': 'sum',
        'ctr': 'mean',
        'roas': 'mean',
        'ctr_flag': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown',
        'roas_flag': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
    }).reset_index()
    
    logger.info(f"Aggregated performance data: {len(performance_agg)} rows")
    
    # Merge enriched with aggregated performance
    merged_df = pd.merge(
        enriched,
        performance_agg,
        on=["cluster_id", "brand_code", "source"],
        how="left"
    )
    
    logger.info(f"Merged data shape: {merged_df.shape}")
    
    # If we have cluster queries, add them
    if cluster_queries is not None:
        # First, let's check what we're merging
        logger.info(f"Cluster queries shape before merge: {cluster_queries.shape}")
        logger.info(f"Sample cluster queries: {cluster_queries.head(2).to_dict()}")
        
        merged_df = pd.merge(
            merged_df,
            cluster_queries,
            on=["cluster_id", "brand_code"],
            how="left"
        )
        logger.info(f"Added all_queries column from clustered data")
        logger.info(f"Rows with all_queries: {merged_df['all_queries'].notna().sum()}")
    
    # Ensure normalized_query is populated
    if merged_df['normalized_query'].isna().any():
        mask = merged_df['normalized_query'].isna()
        merged_df.loc[mask, 'normalized_query'] = merged_df.loc[mask, 'summary'].str[:100]
        logger.info(f"Fixed {mask.sum()} missing normalized_query values")

    required_cols = {
        "cluster_id", "normalized_query", "brand_code", "ctr", "roas", "ctr_flag", "roas_flag"
    }
    missing = required_cols - set(merged_df.columns)
    if missing:
        raise ValueError(f"Missing columns before ad generation: {missing}")
    
    # Save debug info
    merged_df.to_csv("output/debug_merged_for_ads.csv", index=False)
    logger.info("Saved debug file to output/debug_merged_for_ads.csv")

    ads = generate_ads_for_clusters(merged_df)
    
    logger.info(f"Ads generated: {len(ads) if ads is not None else 0}")
    if ads is not None and not ads.empty:
        logger.info(f"Ads by brand: {ads.groupby('brand_code').size().to_dict()}")
        logger.info(f"Average queries used per ad: {ads['queries_used'].mean():.1f}")
    
    return {"ads": ads}

# --- Step 6: Export Final Ads ---
def step_export(state: PipelineState) -> PipelineState:
    logger.info("Step 6: Saving final ad recommendations...")
    save_final_ads(state["ads"], path="output/final_ads.parquet")
    return {"status": "done"}

# --- Build Agentic LangGraph ---
graph = StateGraph(PipelineState)

graph.add_node("cluster", step_cluster)
graph.add_node("summarize_trends", step_trend_summary)
graph.add_node("compute_performance", step_performance)
graph.add_node("enrich", step_enrich)
graph.add_node("generate_ads", step_generate_ads)
graph.add_node("export", step_export)

graph.set_entry_point("cluster")
graph.add_edge("cluster", "summarize_trends")
graph.add_edge("summarize_trends", "compute_performance")
graph.add_edge("compute_performance", "enrich")
graph.add_edge("enrich", "generate_ads")
graph.add_edge("generate_ads", "export")
graph.add_edge("export", END)

compiled = graph.compile()

# --- CLI Entrypoint ---
if __name__ == "__main__":
    logger.info("Starting LangGraph pipeline...")
    try:
        result = compiled.invoke({})
        logger.info("Pipeline finished successfully.")
    except Exception as e:
        logger.exception("Pipeline failed.")
        raise e
