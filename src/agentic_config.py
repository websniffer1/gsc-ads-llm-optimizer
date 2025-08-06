from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field

@dataclass
class PipelineConfig:
    """Configuration for the agentic pipeline"""
    
    # Data paths 
    data_paths: Dict[str, Path] = field(default_factory=lambda: {
        "embeddings": Path("output/query_embeddings_with_source.parquet"),
        "embeddings_alt": Path("output/query_embeddings.parquet"),
        "clustered": Path("output/clustered_queries.parquet"),
        "trends": Path("output/cluster_summaries_langchain.parquet"),
        "trends_alt": Path("output/trend_summaries.parquet"),
        "performance": Path("output/performance_analysis_20250801_124909.parquet"),
        "performance_alt": Path("output/cluster_performance_summary.parquet"),
        "enriched": Path("output/enriched_trend_summaries.parquet"),
        "ads": Path("output/final_ads.parquet"),
        "ads_alt": Path("output/full_joined_ads_data.parquet"),
        "insights": Path("output/pipeline_insights.json"),
        "debug_merged": Path("output/debug_merged_for_ads.csv")
    })
    
    # Raw data paths
    raw_data_paths: Dict[str, Path] = field(default_factory=lambda: {
        "performance": Path("data/ads_performance.csv"),
        "queries": Path("data/search_queries.csv"),
        "ads_data": Path("data/ads_data.csv")
    })
    
    # Clustering parameters by strategy
    clustering_params: Dict[str, Dict] = field(default_factory=lambda: {
        "conservative": {
            "min_samples": 10,
            "eps": 0.5,
            "metric": "cosine"
        },
        "aggressive": {
            "min_samples": 5,
            "eps": 0.3,
            "metric": "cosine"
        },
        "performance_driven": {
            "min_samples": 8,
            "eps": 0.4,
            "metric": "cosine",
            "filter_quantile": 0.7  # Focus on top 30% by impressions
        }
    })
    
    # LLM parameters
    llm_params: Dict[str, any] = field(default_factory=lambda: {
        "model": "Claude",  # or whatever model you're using
        "temperature": 0.7,
        "max_tokens": 500,
        "retry_attempts": 3,
        "retry_delay": 2
    })
    
    # Quality thresholds
    quality_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "clustering": 0.6,      # Minimum cluster balance score
        "trends": 0.8,          # Minimum coverage for trend summaries
        "performance": 0.7,     # Minimum data completeness
        "enrichment": 0.7,      # Minimum enrichment quality
        "ads": 0.7,            # Minimum ad generation quality
        "outlier_ratio": 0.3   # Maximum acceptable outlier ratio
    })
    
    # Goal-specific settings
    goal_settings: Dict[str, Dict] = field(default_factory=lambda: {
        "maximize_ctr": {
            "priority_metric": "ctr",
            "filter_quantile": 0.3,  # Focus on bottom 30% CTR for improvement
            "enrichment_focus": "ctr_optimization"
        },
        "maximize_roas": {
            "priority_metric": "roas",
            "filter_quantile": 0.7,  # Focus on top 30% ROAS for scaling
            "enrichment_focus": "roas_optimization"
        },
        "explore_new_segments": {
            "include_nulls": True,
            "priority_new": True,
            "enrichment_focus": "exploration"
        },
        "quick_wins": {
            "min_impressions": 100,
            "min_confidence": 0.8,
            "skip_enrichment": False,  # Changed to False to match your pipeline
            "filter_median_roas": True
        },
        "balanced_performance": {
            "balance_metrics": ["ctr", "roas", "impressions"],
            "enrichment_focus": "balanced"
        }
    })
    
    # Reuse existing outputs settings
    reuse_settings: Dict[str, bool] = field(default_factory=lambda: {
        "use_existing_clusters": False,
        "use_existing_trends": False,
        "use_existing_performance": False,
        "use_existing_enriched": False,
        "use_existing_ads": False
    })
    
    # Pipeline control
    max_iterations: int = 10
    enable_insights_export: bool = True
    verbose_logging: bool = True
    
    # File format preferences
    save_formats: List[str] = field(default_factory=lambda: ["parquet", "csv"])
    
    def get_clustering_params(self, strategy: str) -> Dict:
        """Get clustering parameters for a specific strategy"""
        return self.clustering_params.get(
            strategy.replace("_clustering", "").lower(),
            self.clustering_params["conservative"]
        )
    
    def get_quality_threshold(self, step: str) -> float:
        """Get quality threshold for a specific step"""
        return self.quality_thresholds.get(step, 0.7)
    
    def get_goal_setting(self, goal: str, setting: str) -> any:
        """Get a specific setting for a goal"""
        goal_key = goal.lower().replace("goal.", "")
        return self.goal_settings.get(goal_key, {}).get(setting)
    
    def should_reuse(self, step: str) -> bool:
        """Check if we should reuse existing output for a step"""
        return self.reuse_settings.get(f"use_existing_{step}", False)
    
    def get_data_path(self, data_type: str, check_exists: bool = True) -> Optional[Path]:
        """Get data path, checking alternatives if needed"""
        primary = self.data_paths.get(data_type)
        if primary and primary.exists():
            return primary
        
        # Check alternative path
        alt = self.data_paths.get(f"{data_type}_alt")
        if alt and alt.exists():
            return alt
        
        # Check raw data
        raw = self.raw_data_paths.get(data_type)
        if raw and raw.exists():
            return raw
        
        return primary if not check_exists else None


# Helper functions to work with your existing scripts

def adapt_clustering_call(df, strategy="conservative", config=None):
    """Adapter to call your clustering.py with strategy-specific params"""
    if config is None:
        config = PipelineConfig()
    
    params = config.get_clustering_params(strategy)
    
    # Import your clustering function
    from clustering import cluster_queries
    
    # Your clustering function might have different parameter names
    # Adjust this mapping based on your actual function signature
    return cluster_queries(
        df,
        min_samples=params.get("min_samples", 10),
        eps=params.get("eps", 0.5)
    )


def adapt_performance_merge(performance_df, clustered_df, config=None):
    """Adapter to use your merge_performance_metrics.py"""
    try:
        from merge_performance_metrics import merge_performance_with_clusters
        return merge_performance_with_clusters(performance_df, clustered_df)
    except ImportError:
        # Fallback if the function doesn't exist
        return performance_df


def check_existing_outputs(config: PipelineConfig) -> Dict[str, bool]:
    """Check which outputs already exist"""
    exists = {}
    for data_type in ["clustered", "trends", "performance", "enriched", "ads"]:
        path = config.get_data_path(data_type, check_exists=True)
        exists[data_type] = path is not None
    return exists


def get_latest_file(pattern: str, directory: Path = Path("output")) -> Optional[Path]:
    """Get the most recent file matching a pattern"""
    files = list(directory.glob(pattern))
    if files:
        return max(files, key=lambda p: p.stat().st_mtime)
    return None


# Usage example
if __name__ == "__main__":
    config = PipelineConfig()
    
    # Check what outputs exist
    existing = check_existing_outputs(config)
    print("Existing outputs:")
    for output, exists in existing.items():
        print(f"  {output}: {'✓' if exists else '✗'}")
    
    # Example: Enable reuse of existing clusters
    config.reuse_settings["use_existing_clusters"] = True
    
    # Example: Get clustering parameters for aggressive strategy
    aggressive_params = config.get_clustering_params("aggressive")
    print(f"\nAggressive clustering params: {aggressive_params}")
    
    # Example: Check quality threshold
    cluster_threshold = config.get_quality_threshold("clustering")
    print(f"\nClustering quality threshold: {cluster_threshold}")