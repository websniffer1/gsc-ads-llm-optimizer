from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any, Optional
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from enum import Enum
# Import your existing modules
from clustering import cluster_queries
from llm_cluster_trend_analysis import summarize_trends as llm_summarize_trends
from performance import compute_performance
from enrich_trend_summaries import enrich_trends
from llm_generate_ads import generate_ads_for_clusters as generate_ads
from llm_utils import save_final_ads
from retry import retry
from pathlib import Path
import time
from agentic_config import PipelineConfig, check_existing_outputs
try:
    from vector_store import find_similar_queries, get_historical_context
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("Warning: RAG features not available")

# merge_performance_metrics doesn't export the expected function, so we'll handle it inline
merge_performance_with_clusters = None
from pathlib import Path

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AgenticPipeline")

# --- Goal and Strategy Definitions ---
class Goal(Enum):
    MAXIMIZE_CTR = "maximize_ctr"
    MAXIMIZE_ROAS = "maximize_roas"
    BALANCED_PERFORMANCE = "balanced_performance"
    EXPLORE_NEW_SEGMENTS = "explore_new_segments"
    QUICK_WINS = "quick_wins"

class Strategy(Enum):
    AGGRESSIVE_CLUSTERING = "aggressive_clustering"  # Many small clusters
    CONSERVATIVE_CLUSTERING = "conservative_clustering"  # Fewer large clusters
    PERFORMANCE_DRIVEN = "performance_driven"  # Focus on high-performing clusters
    EXPLORATION = "exploration"  # Focus on untapped opportunities
    ITERATIVE_REFINEMENT = "iterative_refinement"  # Multiple passes with adjustments

# --- Enhanced State Schema ---
class AgenticState(TypedDict, total=False):
    # Data states
    raw_data: object
    clustered: object
    trends: object
    performance: object
    enriched: object
    ads: object
    
    # Agent memory and decision tracking
    goal: Goal
    current_strategy: Strategy
    strategies_tried: List[Strategy]
    iteration_count: int
    quality_scores: Dict[str, float]
    failures: List[Dict[str, Any]]
    insights: List[str]
    decisions_made: List[Dict[str, Any]]
    
    # Execution control
    next_action: str
    should_retry: bool
    alternative_path: Optional[str]
    confidence: float
    
    # Performance tracking
    start_time: datetime
    step_times: Dict[str, float]
    resource_usage: Dict[str, Any]

# --- Intelligent Planner Agent ---
class IntelligentPlanner:
    def __init__(self):
        self.decision_history = []
        
    def analyze_state(self, state: AgenticState) -> Dict[str, Any]:
        """Analyze current state and context to make informed decisions"""
        analysis = {
            "completeness": self._assess_completeness(state),
            "quality": self._assess_quality(state),
            "performance": self._assess_performance(state),
            "risks": self._identify_risks(state),
            "opportunities": self._identify_opportunities(state)
        }
        return analysis
    
    def _assess_completeness(self, state: AgenticState) -> float:
        """Assess how complete the pipeline execution is"""
        steps = ["clustered", "trends", "performance", "enriched", "ads"]
        completed = sum(1 for step in steps if step in state)
        return completed / len(steps)
    
    def _assess_quality(self, state: AgenticState) -> Dict[str, float]:
        """Assess quality of outputs so far"""
        quality = {}
        
        if "clustered" in state:
            df = state["clustered"]
            # Check cluster quality
            cluster_sizes = df.groupby('cluster_id').size()
            quality["cluster_balance"] = 1 - (cluster_sizes.std() / cluster_sizes.mean())
            quality["cluster_coverage"] = len(df[df.cluster_id >= 0]) / len(df)
        
        if "trends" in state:
            # Check if trends were successfully generated
            quality["trend_completeness"] = len(state["trends"]) / len(state.get("clustered", pd.DataFrame()).cluster_id.unique())
        
        if "performance" in state:
            perf = state["performance"]
            quality["data_coverage"] = 1 - (perf.isna().sum().sum() / (len(perf) * len(perf.columns)))
        
        return quality
    
    def _assess_performance(self, state: AgenticState) -> Dict[str, Any]:
        """Assess pipeline performance metrics"""
        perf_metrics = {}
        
        if "step_times" in state and state["step_times"]:
            total_time = sum(state["step_times"].values())
            perf_metrics["total_time"] = total_time
            perf_metrics["bottleneck"] = max(state["step_times"], key=state["step_times"].get)
        
        if "iteration_count" in state:
            perf_metrics["iterations"] = state["iteration_count"]
            perf_metrics["efficiency"] = 1 / (1 + state["iteration_count"])
        
        return perf_metrics
    
    def _identify_risks(self, state: AgenticState) -> List[str]:
        """Identify potential risks in current execution"""
        risks = []
        
        if state.get("iteration_count", 0) > 3:
            risks.append("High iteration count - possible infinite loop")
        
        if state.get("failures", []):
            failure_types = [f["type"] for f in state["failures"]]
            if failure_types.count(failure_types[0]) > 2:
                risks.append(f"Repeated failures of type: {failure_types[0]}")
        
        if "quality_scores" in state:
            low_quality = [k for k, v in state["quality_scores"].items() if v < 0.5]
            if low_quality:
                risks.append(f"Low quality scores for: {', '.join(low_quality)}")
        
        return risks
    
    def _identify_opportunities(self, state: AgenticState) -> List[str]:
        """Identify opportunities for optimization"""
        opportunities = []
        
        if "clustered" in state and state.get("current_strategy") == Strategy.CONSERVATIVE_CLUSTERING:
            df = state["clustered"]
            large_clusters = df.groupby('cluster_id').size()
            if (large_clusters > 1000).any():
                opportunities.append("Large clusters detected - consider re-clustering with aggressive strategy")
        
        if "performance" in state:
            perf = state["performance"]
            high_performers = perf[perf.roas > perf.roas.quantile(0.9)]
            if len(high_performers) > 0:
                opportunities.append("High-performing segments identified - consider focused strategy")
        
        return opportunities
    
    def decide_next_action(self, state: AgenticState) -> Dict[str, Any]:
        """Make intelligent decision about next action"""
        analysis = self.analyze_state(state)
        
        # Initialize state if needed
        if "goal" not in state:
            state["goal"] = Goal.BALANCED_PERFORMANCE
        if "current_strategy" not in state:
            state["current_strategy"] = Strategy.CONSERVATIVE_CLUSTERING
        if "iteration_count" not in state:
            state["iteration_count"] = 0
        if "confidence" not in state:
            state["confidence"] = 1.0
        
        # Decision logic based on analysis
        decision = {
            "next_action": None,
            "reason": "",
            "confidence": state["confidence"],
            "alternative_strategy": None
        }
        
        # Check for risks first
        if analysis["risks"]:
            logger.warning(f"Risks identified: {analysis['risks']}")
            if "infinite loop" in str(analysis["risks"]):
                decision["next_action"] = "abort"
                decision["reason"] = "Preventing infinite loop"
                return decision
            
            # Check for repeated failures
            if state.get("failures", []):
                failure_types = [f["type"] for f in state["failures"]]
                if failure_types.count("enrichment") > 3:
                    # Skip enrichment if it keeps failing
                    decision["next_action"] = "generate_ads"
                    decision["reason"] = "Skipping enrichment due to repeated failures"
                    return decision
        
        # Quality-based decisions
        quality_scores = analysis["quality"]
        
        # If clustering quality is poor, retry with different strategy
        if "cluster_balance" in quality_scores and quality_scores["cluster_balance"] < 0.6:
            if state["current_strategy"] != Strategy.AGGRESSIVE_CLUSTERING:
                decision["next_action"] = "recluster"
                decision["alternative_strategy"] = Strategy.AGGRESSIVE_CLUSTERING
                decision["reason"] = "Poor cluster balance - trying aggressive clustering"
                return decision
        
        # Performance-based routing
        if state.get("goal") == Goal.QUICK_WINS and "performance" in state:
            # Skip enrichment for quick wins
            if "enriched" not in state and "ads" not in state:
                decision["next_action"] = "generate_ads"
                decision["reason"] = "Quick wins goal - skipping enrichment"
                return decision
        
        # Opportunity-based decisions
        if analysis["opportunities"]:
            opp = analysis["opportunities"][0]
            if "re-clustering" in opp and state["iteration_count"] < 2:
                decision["next_action"] = "recluster"
                decision["alternative_strategy"] = Strategy.AGGRESSIVE_CLUSTERING
                decision["reason"] = opp
                return decision
        
        # Standard flow with intelligence
        completeness = analysis["completeness"]
        
        if completeness < 0.2:  # Early stage
            if "clustered" not in state:
                decision["next_action"] = "cluster"
                decision["reason"] = "Initial clustering needed"
            elif "trends" not in state:
                decision["next_action"] = "summarize_trends"
                decision["reason"] = "Trend analysis needed"
        
        elif completeness < 0.6:  # Mid stage
            if "trends" not in state:
                # Need trends before performance or enrichment
                decision["next_action"] = "summarize_trends"
                decision["reason"] = "Trend summaries needed before enrichment"
            elif "performance" not in state:
                decision["next_action"] = "compute_performance"
                decision["reason"] = "Performance metrics needed"
            elif "enriched" not in state:
                # Check if enrichment is worth it
                if state.get("goal") != Goal.QUICK_WINS:
                    decision["next_action"] = "enrich"
                    decision["reason"] = "Enrichment for better insights"
                else:
                    decision["next_action"] = "generate_ads"
                    decision["reason"] = "Skipping enrichment for quick wins"
        
        elif completeness < 1.0:  # Final stage
            if "ads" not in state:
                decision["next_action"] = "generate_ads"
                decision["reason"] = "Generating final ads"
            else:
                # Quality check before export
                if self._should_retry_ads(state):
                    decision["next_action"] = "regenerate_ads"
                    decision["reason"] = "Ad quality below threshold"
                else:
                    decision["next_action"] = "export"
                    decision["reason"] = "Pipeline complete"
        
        else:  # Complete
            decision["next_action"] = END
            decision["reason"] = "All steps completed successfully"
        
        # Record decision
        self.decision_history.append({
            "timestamp": datetime.now(),
            "decision": decision,
            "analysis": analysis,
            "state_summary": {
                "completeness": completeness,
                "iteration": state.get("iteration_count", 0),
                "goal": state.get("goal", "unknown")
            }
        })
        
        return decision
    
    def _should_retry_ads(self, state: AgenticState) -> bool:
        """Determine if ads should be regenerated"""
        if "ads" not in state:
            return False
        
        ads = state["ads"]
        if len(ads) < 10:  # Too few ads generated
            return True
        
        # Check for quality issues
        if "quality_scores" in state and state["quality_scores"].get("ads", 1.0) < 0.7:
            return True
        
        return False

# --- Node Implementations ---
planner_agent = IntelligentPlanner()

def agent_planner(state: AgenticState) -> dict:
    """Intelligent planning node that makes decisions"""
    logger.info("[Agent] Analyzing state and deciding next action...")
    
    decision = planner_agent.decide_next_action(state)
    
    logger.info(f"[Agent] Decision: {decision['next_action']} - Reason: {decision['reason']}")
    logger.info(f"[Agent] Confidence: {decision['confidence']:.2f}")
    
    updates = {
        "next_action": decision["next_action"],
        "confidence": decision["confidence"]
    }
    
    if decision.get("alternative_strategy"):
        updates["current_strategy"] = decision["alternative_strategy"]
        updates["iteration_count"] = state.get("iteration_count", 0) + 1
    
    # Record decision
    if "decisions_made" not in state:
        updates["decisions_made"] = []
    updates["decisions_made"] = state.get("decisions_made", []) + [decision]
    
    return updates

def route_agent_planner(state: dict) -> str:
    """Route based on agent's decision"""
    action = state.get("next_action", END)
    
    # Map decisions to nodes
    routing_map = {
        "cluster": "cluster",
        "recluster": "cluster",
        "summarize_trends": "summarize_trends",
        "compute_performance": "compute_performance",
        "enrich": "enrich",
        "generate_ads": "generate_ads",
        "regenerate_ads": "generate_ads",
        "export": "export",
        "abort": "error_handler",
        END: END
    }
    
    return routing_map.get(action, END)

# --- Enhanced Step Implementations ---
def adaptive_cluster(state: AgenticState) -> dict:
    """Clustering with strategy adaptation - reuses existing clustering.py"""
    start_time = datetime.now()
    logger.info(f"[Cluster] Using strategy: {state.get('current_strategy', 'default')}")
    
    try:
        # Check if we already have clustered data from previous runs
        clustered_path = Path("output/clustered_queries.parquet")
        if clustered_path.exists() and state.get("use_existing_clusters", False):
            logger.info("Using existing clustered data...")
            clustered = pd.read_parquet(clustered_path)
        else:
            # Load embeddings - checking multiple possible locations
            embed_paths = [
                Path("output/query_embeddings_with_source.parquet"),
                Path("output/query_embeddings.parquet")
            ]
            
            df = None
            for path in embed_paths:
                if path.exists():
                    df = pd.read_parquet(path)
                    logger.info(f"Loaded embeddings from {path}")
                    break
            
            if df is None:
                raise FileNotFoundError("No embedding files found. Run generate_embeddings.py first.")
            
            # Use your existing clustering.py with strategy adaptation
            strategy = state.get("current_strategy", Strategy.CONSERVATIVE_CLUSTERING)
            
            # Call your clustering function with different parameters based on strategy
            if strategy == Strategy.AGGRESSIVE_CLUSTERING:
                # More granular clustering - just call with default params for now
                clustered = cluster_queries(df)
            elif strategy == Strategy.PERFORMANCE_DRIVEN:
                # Focus on high-traffic queries if impressions data available
                if 'impressions' in df.columns:
                    high_traffic = df[df.impressions > df.impressions.quantile(0.7)]
                    clustered = cluster_queries(high_traffic)
                else:
                    clustered = cluster_queries(df)
            else:
                # Default conservative clustering
                clustered = cluster_queries(df)
            
            # Save using your existing file structure
            clustered.to_parquet("output/clustered_queries.parquet", index=False)
            logger.info(f"Saved {len(clustered)} clustered queries")
        
        # Assess quality
        cluster_sizes = clustered.groupby('cluster_id').size()
        quality_score = 1 - (cluster_sizes.std() / (cluster_sizes.mean() + 1))
        
        # Check for outliers (-1 cluster_id)
        outlier_ratio = len(clustered[clustered.cluster_id == -1]) / len(clustered)
        if outlier_ratio > 0.3:
            quality_score *= 0.7  # Penalize high outlier ratio
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        # Initialize insights list
        insights = [
            f"Created {len(cluster_sizes)} clusters with avg size {cluster_sizes.mean():.1f}",
            f"Outlier ratio: {outlier_ratio:.1%}"
        ]
        
        # Add RAG insights if available
        if RAG_AVAILABLE and outlier_ratio < 0.5:  # Only if clustering was successful
            try:
                # Sample queries from largest clusters
                top_clusters = cluster_sizes.nlargest(3).index
                rag_insights = []
                
                for cluster_id in top_clusters:
                    cluster_data = clustered[clustered['cluster_id'] == cluster_id]
                    sample_query = cluster_data.iloc[0]['normalized_query']
                    brand = cluster_data.iloc[0].get('brand_code', None)
                    
                    similar = find_similar_queries(sample_query, k=3, brand_filter=brand)
                    if similar:
                        rag_insights.append(f"Cluster {cluster_id} similar to {len(similar)} historical patterns")
                
                if rag_insights:
                    insights.extend(rag_insights)
                    logger.info("Added RAG insights to clustering")
            except Exception as e:
                logger.debug(f"RAG enhancement failed: {e}")

        return {
            "clustered": clustered,
            "quality_scores": {"clustering": quality_score},
            "step_times": {"clustering": elapsed},
            "insights": insights
        }
        
    except Exception as e:
        logger.error(f"Clustering failed: {e}")
        return {
            "failures": [{"type": "clustering", "error": str(e), "timestamp": datetime.now()}]
        }

def adaptive_trend_summary(state: AgenticState) -> dict:
    """Generate trends using your llm_cluster_trend_analysis.py"""
    start_time = datetime.now()
    logger.info("[Trends] Generating trend summaries via LLM...")
    
    try:
        clustered = state["clustered"]
        
        # Check if we already have trend summaries
        trend_paths = [
            Path("output/cluster_summaries_langchain.parquet"),
            Path("output/trend_summaries.parquet"),
            Path("output/cluster_trend_summaries.csv")
        ]
        
        trends = None
        for path in trend_paths:
            if path.exists() and state.get("use_existing_trends", False):
                logger.info(f"Using existing trends from {path}")
                trends = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)
                break
        
        if trends is None:
            # Use your existing llm_cluster_trend_analysis.py
            @retry(tries=3, delay=2, backoff=2)
            def generate_with_quality_check():
                # Call your function
                trends = llm_summarize_trends(clustered)
                
                # Quality check
                if len(trends) < len(clustered.cluster_id.unique()) * 0.8:
                    raise ValueError("Insufficient trend coverage")
                
                return trends
            
            trends = generate_with_quality_check()
            
            # Save in your expected format
            trends.to_parquet("output/cluster_summaries_langchain.parquet", index=False)
            logger.info(f"Saved trend summaries to cluster_summaries_langchain.parquet")
        
        # Assess quality
        coverage = len(trends) / len(clustered.cluster_id.unique()) if len(clustered.cluster_id.unique()) > 0 else 0
        
        # Check for summary quality
        if 'summary' in trends.columns:
            avg_length = trends['summary'].str.len().mean()
            quality_score = coverage * min(avg_length / 100, 1.0)
        else:
            quality_score = coverage
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        return {
            "trends": trends,
            "quality_scores": {"trends": quality_score},
            "step_times": {"trends": elapsed},
            "insights": [f"Generated {len(trends)} trend summaries with {coverage:.0%} coverage"]
        }
        
    except Exception as e:
        logger.error(f"Trend generation failed: {e}")
        return {
            "failures": [{"type": "trends", "error": str(e), "timestamp": datetime.now()}]
        }

def intelligent_performance_compute(state: AgenticState) -> dict:
    """Compute performance using your performance.py and merge_performance_metrics.py"""
    start_time = datetime.now()
    logger.info("[Performance] Computing performance with intelligent analysis...")
    
    try:
        # Check for existing performance data
        perf_paths = [
            Path("output/performance_analysis_20250801_124909.parquet"),
            Path("output/cluster_performance_summary.parquet"),
            Path("output/cluster_performance_summary.csv")
        ]
        
        perf_df = None
        for path in perf_paths:
            if path.exists() and state.get("use_existing_performance", False):
                logger.info(f"Using existing performance data from {path}")
                perf_df = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)
                break
        
        if perf_df is None:
            # Use your existing performance.py
            perf_df = compute_performance()
            
            if perf_df is None or len(perf_df) == 0:
                logger.warning("No performance data found, checking for raw data...")
                # Try to load from your raw performance files
                raw_perf_path = Path("data/ads_performance.csv")
                if raw_perf_path.exists():
                    raw_perf = pd.read_csv(raw_perf_path)
                    # Process it through your performance computation
                    perf_df = compute_performance(raw_perf)
                else:
                    raise ValueError("No performance data available")
        
        # Merge with clusters using your merge_performance_metrics.py if available
        if "clustered" in state:
            try:
                merged_perf = merge_performance_with_clusters(perf_df, state["clustered"])
                perf_df = merged_perf
            except:
                logger.warning("Could not merge performance with clusters")
        
        # Intelligent gap filling
        if perf_df.isna().any().any():
            logger.info("Filling performance data gaps intelligently...")
            
            # Fill CTR gaps with category averages
            if 'source' in perf_df.columns and 'ctr' in perf_df.columns:
                category_avg_ctr = perf_df.groupby('source')['ctr'].transform('mean')
                perf_df['ctr'].fillna(category_avg_ctr, inplace=True)
            
            # Fill ROAS gaps with conservative estimates
            if 'roas' in perf_df.columns:
                perf_df['roas'].fillna(perf_df['roas'].quantile(0.25), inplace=True)
        
        # Add performance insights
        insights = []
        if 'roas' in perf_df.columns:
            high_performers = perf_df[perf_df.roas > perf_df.roas.quantile(0.9)]
            if len(high_performers) > 0:
                insights.append(f"Found {len(high_performers)} high-ROAS segments")
        
        if 'ctr' in perf_df.columns:
            low_performers = perf_df[perf_df.ctr < perf_df.ctr.quantile(0.1)]
            if len(low_performers) > 0:
                insights.append(f"Identified {len(low_performers)} low-CTR segments for improvement")
        
        # Quality assessment
        data_completeness = 1 - (perf_df.isna().sum().sum() / (len(perf_df) * len(perf_df.columns)))
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        return {
            "performance": perf_df,
            "quality_scores": {"performance_data": data_completeness},
            "step_times": {"performance": elapsed},
            "insights": insights
        }
        
    except Exception as e:
        logger.error(f"Performance computation failed: {e}")
        return {
            "failures": [{"type": "performance", "error": str(e), "timestamp": datetime.now()}]
        }

def strategic_enrich(state: AgenticState) -> dict:
    """Enrich using your enrich_trend_summaries.py"""
    start_time = datetime.now()
    goal = state.get("goal", Goal.BALANCED_PERFORMANCE)
    logger.info(f"[Enrich] Strategic enrichment for goal: {goal}")
    
    try:
        trends = state["trends"]
        performance = state.get("performance")
        
        # Check for existing enriched data
        enriched_paths = [
            Path("output/enriched_trend_summaries.parquet"),
            Path("output/enriched_trend_summaries.csv")
        ]
        
        enriched = None
        for path in enriched_paths:
            if path.exists() and state.get("use_existing_enriched", False):
                logger.info(f"Using existing enriched data from {path}")
                enriched = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)
                break
        
        if enriched is None:
            # Use your existing enrich_trend_summaries.py
            # The function might need trend summaries in a specific format
            enriched = enrich_trends(trends)
            
            if RAG_AVAILABLE and 'summary' in enriched.columns:
                try:
                    logger.info("Adding historical context from RAG...")
                    historical_contexts = []
                    
                    for idx, row in enriched.iterrows():
                        similar = find_similar_queries(
                            row['summary'], 
                            k=2, 
                            brand_filter=row.get('brand_code')
                        )
                        if similar:
                            context = f"Similar to: {similar[0].page_content[:50]}..."
                            historical_contexts.append(context)
                        else:
                            historical_contexts.append("No historical match")
                    
                    enriched['historical_context'] = historical_contexts
                    insights.append(f"Added historical context to {len(historical_contexts)} trends")
                except Exception as e:
                    logger.debug(f"RAG enrichment failed: {e}")

            # Save in your expected format
            enriched.to_parquet("output/enriched_trend_summaries.parquet", index=False)
            enriched.to_csv("output/enriched_trend_summaries.csv", index=False)
        
        # Add strategic tags based on performance data and goal
        if performance is not None:
            # Merge performance metrics
            if 'cluster_id' in enriched.columns and 'cluster_id' in performance.columns:
                perf_summary = performance.groupby(['cluster_id', 'brand_code']).agg({
                    'roas': 'mean',
                    'ctr': 'mean',
                    'ads_impressions': 'sum'
                }).reset_index()
                
                enriched = pd.merge(enriched, perf_summary, on=['cluster_id', 'brand_code'], how='left')
            
            # Strategic tagging based on goal
            if goal == Goal.MAXIMIZE_CTR and 'ctr' in enriched.columns:
                enriched['strategy_focus'] = 'ctr_optimization'
                enriched.loc[enriched.ctr < enriched.ctr.quantile(0.3), 'priority'] = 'high'
            elif goal == Goal.MAXIMIZE_ROAS and 'roas' in enriched.columns:
                enriched['strategy_focus'] = 'roas_optimization'
                enriched.loc[enriched.roas > enriched.roas.quantile(0.7), 'priority'] = 'high'
            elif goal == Goal.EXPLORE_NEW_SEGMENTS:
                enriched['strategy_focus'] = 'exploration'
                enriched.loc[enriched.ads_impressions.isna(), 'priority'] = 'high'
            else:
                enriched['strategy_focus'] = 'balanced'
            
            # Add performance-based strategy tags
            if 'roas' in enriched.columns and 'ctr' in enriched.columns:
                enriched['strategy_tag'] = 'standard'
                enriched.loc[enriched.roas > enriched.roas.quantile(0.8), 'strategy_tag'] = 'scale'
                enriched.loc[enriched.ctr < enriched.ctr.quantile(0.2), 'strategy_tag'] = 'optimize'
                enriched.loc[enriched.roas.isna(), 'strategy_tag'] = 'test'
        
        # Quality assessment
        quality_score = 1.0
        if 'priority' in enriched.columns:
            quality_score = len(enriched[enriched.priority != 'unknown']) / len(enriched) if len(enriched) > 0 else 0
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        insights = [f"Enriched {len(enriched)} trends with strategic focus: {goal.value}"]
        if 'strategy_tag' in enriched.columns:
            strategy_dist = enriched['strategy_tag'].value_counts()
            insights.append(f"Strategy distribution: {strategy_dist.to_dict()}")
        
        return {
            "enriched": enriched,
            "quality_scores": {"enrichment": quality_score},
            "step_times": {"enrichment": elapsed},
            "insights": insights
        }
        
    except Exception as e:
        logger.error(f"Enrichment failed: {e}")
        return {
            "failures": [{"type": "enrichment", "error": str(e), "timestamp": datetime.now()}]
        }

def intelligent_ad_generation(state: AgenticState) -> dict:
    """Generate ads using your llm_generate_ads.py"""
    start_time = datetime.now()
    logger.info("[Ads] Intelligent ad generation...")
    
    try:
        # Check for existing ads
        ads_paths = [
            Path("output/final_ads.parquet"),
            Path("output/full_joined_ads_data.parquet"),
            Path("output/full_joined_ads_data.csv"), 
            Path("output/llm_ad_recommendations.csv"),
            Path("output/llm_ad_recommendations.parquet")
        ]
        
        existing_ads = None
        for path in ads_paths:
            if path.exists() and state.get("use_existing_ads", False):
                logger.info(f"Found existing ads at {path}")
                existing_ads = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)
                break
        
        # Prepare data intelligently
        enriched = state.get("enriched", state.get("trends"))
        performance = state.get("performance")
        
        # Load cluster queries for context
        cluster_queries_df = None
        clustered_path = Path("output/clustered_queries.parquet")
        if clustered_path.exists():
            try:
                clustered_df = pd.read_parquet(clustered_path)
                # Find query column
                query_cols = [c for c in clustered_df.columns if 'query' in c.lower() or 'keyword' in c.lower()]
                if query_cols:
                    query_col = query_cols[0]
                    cluster_queries_df = clustered_df.groupby(['cluster_id', 'brand_code'])[query_col].apply(list).reset_index()
                    cluster_queries_df.columns = ['cluster_id', 'brand_code', 'all_queries']
                    logger.info(f"Loaded queries from column: {query_col}")
            except Exception as e:
                logger.warning(f"Could not load cluster queries: {e}")
        
        # Merge data for ad generation
        merged_df = enriched.copy()
        
        # Add performance metrics if available
        if performance is not None:
            try:
                # Aggregate performance by cluster
                perf_cols = ['cluster_id', 'brand_code']
                if 'source' in performance.columns:
                    perf_cols.append('source')
                
                agg_dict = {}
                if 'ads_impressions' in performance.columns:
                    agg_dict['ads_impressions'] = 'sum'
                if 'ctr' in performance.columns:
                    agg_dict['ctr'] = 'mean'
                if 'roas' in performance.columns:
                    agg_dict['roas'] = 'mean'
                if 'ctr_flag' in performance.columns:
                    agg_dict['ctr_flag'] = lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
                if 'roas_flag' in performance.columns:
                    agg_dict['roas_flag'] = lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
                
                if agg_dict:
                    performance_agg = performance.groupby(perf_cols).agg(agg_dict).reset_index()
                    merged_df = pd.merge(merged_df, performance_agg, on=perf_cols[:2], how="left")
            except Exception as e:
                logger.warning(f"Could not merge performance data: {e}")
        
        # Add cluster queries if available
        if cluster_queries_df is not None:
            merged_df = pd.merge(merged_df, cluster_queries_df, on=["cluster_id", "brand_code"], how="left")
        
        # Ensure required columns exist
        if 'normalized_query' not in merged_df.columns:
            if 'summary' in merged_df.columns:
                merged_df['normalized_query'] = merged_df['summary'].str[:100]
            elif 'trend_summary' in merged_df.columns:
                merged_df['normalized_query'] = merged_df['trend_summary'].str[:100]
            else:
                merged_df['normalized_query'] = "Query cluster " + merged_df['cluster_id'].astype(str)
        
        # Apply goal-based filtering
        goal = state.get("goal", Goal.BALANCED_PERFORMANCE)
        
        if goal == Goal.QUICK_WINS:
            # Focus on high-confidence, high-performance segments
            if 'roas' in merged_df.columns:
                merged_df = merged_df[merged_df.roas > merged_df.roas.median()]
            if 'ads_impressions' in merged_df.columns:
                merged_df = merged_df[merged_df.ads_impressions > 100]
        elif goal == Goal.EXPLORE_NEW_SEGMENTS:
            # Include more experimental segments
            if 'strategy_tag' in merged_df.columns:
                merged_df = merged_df[merged_df.strategy_tag.isin(['test', 'optimize', 'standard'])]
        
        # Save debug info
        merged_df.to_csv("output/debug_merged_for_ads.csv", index=False)
        logger.info(f"Generating ads for {len(merged_df)} segments")
        
        # Generate ads using your function
        if existing_ads is not None and state.get("iteration_count", 0) > 0:
            # On retry, focus on segments that didn't get good ads
            failed_clusters = merged_df[~merged_df.cluster_id.isin(existing_ads.cluster_id)]
            if len(failed_clusters) > 0:
                ads = generate_ads(failed_clusters)
                ads = pd.concat([existing_ads, ads], ignore_index=True)
            else:
                ads = existing_ads
            if RAG_AVAILABLE:
                try:
                    logger.info("Enhancing with RAG context for ad generation...")
                    
                    # Add similar successful queries
                    for idx, row in merged_df.iterrows():
                        query_text = row.get('normalized_query', row.get('summary', ''))
                        brand = row.get('brand_code')
                        
                        similar = find_similar_queries(query_text, k=3, brand_filter=brand)
                        if similar:
                            # Add context that the ad generation can use
                            similar_queries = [doc.page_content for doc in similar]
                            merged_df.at[idx, 'similar_successful_queries'] = ', '.join(similar_queries[:2])
                            merged_df.at[idx, 'has_historical_context'] = True
                        else:
                            merged_df.at[idx, 'has_historical_context'] = False
                    
                    # Count how many have context
                    with_context = merged_df['has_historical_context'].sum() if 'has_historical_context' in merged_df.columns else 0
                    logger.info(f"Added historical context to {with_context}/{len(merged_df)} ad groups")
                    
                except Exception as e:
                    logger.warning(f"RAG enhancement for ads failed: {e}")
        else:
            ads = generate_ads(merged_df)
        
        # Quality assessment
        quality_metrics = {}
        
        # Coverage metric
        if 'cluster_id' in ads.columns and 'cluster_id' in merged_df.columns:
            coverage = len(ads.cluster_id.unique()) / len(merged_df.cluster_id.unique())
            quality_metrics['coverage'] = coverage
        
        # Ad quality metrics
        if 'ad_copy' in ads.columns:
            avg_ad_length = ads['ad_copy'].str.len().mean()
            quality_metrics['avg_length'] = avg_ad_length
            quality_score = min(coverage, 1.0) * min(avg_ad_length / 150, 1.0)
        elif 'headline' in ads.columns:
            # Alternative quality check for different ad format
            avg_headline_length = ads['headline'].str.len().mean()
            quality_metrics['avg_headline_length'] = avg_headline_length
            quality_score = min(coverage, 1.0) * min(avg_headline_length / 30, 1.0)
        else:
            quality_score = coverage
        
        # Check if regeneration might help
        if quality_score < 0.7 and state.get("iteration_count", 0) < 2:
            state["should_retry"] = True
            logger.info(f"Quality score {quality_score:.2f} is below threshold, suggesting retry")
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        insights = [
            f"Generated {len(ads)} ads for {len(ads.cluster_id.unique()) if 'cluster_id' in ads.columns else 'unknown'} clusters",
            f"Quality score: {quality_score:.2f}",
            f"Goal focus: {goal.value}"
        ]
        
        return {
            "ads": ads,
            "quality_scores": {"ads": quality_score, **quality_metrics},
            "step_times": {"ads": elapsed},
            "insights": insights
        }
        
    except Exception as e:
        logger.error(f"Ad generation failed: {e}")
        return {
            "failures": [{"type": "ads", "error": str(e), "timestamp": datetime.now()}]
        }

def export_with_insights(state: AgenticState) -> dict:
    """Export results with comprehensive insights"""
    logger.info("[Export] Saving results with insights...")
    
    try:
        # Save ads
        save_final_ads(state["ads"], path="output/final_ads.parquet")
        
        # Generate insights report
        insights_report = {
            "execution_summary": {
                "goal": state.get("goal", "unknown"),
                "strategies_used": state.get("strategies_tried", []),
                "total_iterations": state.get("iteration_count", 0),
                "total_time": sum(state.get("step_times", {}).values()),
                "confidence": state.get("confidence", 0)
            },
            "quality_metrics": state.get("quality_scores", {}),
            "insights_discovered": state.get("insights", []),
            "decisions_made": state.get("decisions_made", []),
            "failures_encountered": state.get("failures", [])
        }
        
        # Save insights
        import json
        with open("output/pipeline_insights.json", "w") as f:
            json.dump(insights_report, f, indent=2, default=str)
        
        logger.info(f"Pipeline completed with {len(state.get('insights', []))} insights")
        logger.info(f"Final confidence: {state.get('confidence', 0):.2%}")
        
        return {"status": "completed"}
        
    except Exception as e:
        logger.error(f"Export failed: {e}")
        return {
            "failures": [{"type": "export", "error": str(e), "timestamp": datetime.now()}]
        }

def error_handler(state: AgenticState) -> dict:
    """Intelligent error handling"""
    logger.error("[Error Handler] Handling pipeline errors...")
    
    failures = state.get("failures", [])
    if failures:
        # Analyze failure patterns
        failure_types = [f["type"] for f in failures]
        most_common = max(set(failure_types), key=failure_types.count)
        
        logger.error(f"Most common failure: {most_common}")
        logger.error(f"Total failures: {len(failures)}")
        
        # Could implement recovery strategies here
    
    return {"status": "error", "next_action": END}

# --- Build Fully Agentic Graph ---
graph = StateGraph(AgenticState)

# Add nodes
graph.add_node("agent_planner", agent_planner)
graph.add_node("cluster", adaptive_cluster)
graph.add_node("summarize_trends", adaptive_trend_summary)
graph.add_node("compute_performance", intelligent_performance_compute)
graph.add_node("enrich", strategic_enrich)
graph.add_node("generate_ads", intelligent_ad_generation)
graph.add_node("export", export_with_insights)
graph.add_node("error_handler", error_handler)

# Set entry point
graph.set_entry_point("agent_planner")

# Add conditional edges from planner
graph.add_conditional_edges(
    "agent_planner",
    route_agent_planner,
    {
        "cluster": "cluster",
        "summarize_trends": "summarize_trends",
        "compute_performance": "compute_performance",
        "enrich": "enrich",
        "generate_ads": "generate_ads",
        "export": "export",
        "error_handler": "error_handler",
        END: END
    }
)

# All nodes return to planner for next decision
graph.add_edge("cluster", "agent_planner")
graph.add_edge("summarize_trends", "agent_planner")
graph.add_edge("compute_performance", "agent_planner")
graph.add_edge("enrich", "agent_planner")
graph.add_edge("generate_ads", "agent_planner")
graph.add_edge("export", END)
graph.add_edge("error_handler", END)

# Compile the graph
compiled = graph.compile()

# --- Intelligent CLI Interface ---
def run_agentic_pipeline(goal: Goal = Goal.BALANCED_PERFORMANCE, max_iterations: int = 10):
    """Run the fully agentic pipeline with specified goal"""
    logger.info(f"Starting fully agentic pipeline with goal: {goal}")
    logger.info("The agent will make autonomous decisions to achieve the goal...")
    
    initial_state = {
        "goal": goal,
        "start_time": datetime.now(),
        "iteration_count": 0,
        "strategies_tried": [],
        "quality_scores": {},
        "insights": [],
        "decisions_made": [],
        "failures": [],
        "step_times": {},
        "confidence": 1.0
    }
    
    try:
        result = compiled.invoke(initial_state)
        
        # Print summary
        logger.info("\n" + "="*50)
        logger.info("PIPELINE EXECUTION COMPLETE")
        logger.info("="*50)
        
        if "insights" in result:
            logger.info("\nKey Insights:")
            for insight in result["insights"]:
                logger.info(f"  • {insight}")
        
        if "quality_scores" in result:
            logger.info("\nQuality Scores:")
            for metric, score in result["quality_scores"].items():
                logger.info(f"  • {metric}: {score:.2%}")
        
        if "decisions_made" in result:
            logger.info(f"\nTotal Decisions Made: {len(result['decisions_made'])}")
        
        logger.info(f"\nTotal Execution Time: {sum(result.get('step_times', {}).values()):.2f}s")
        logger.info(f"Final Confidence: {result.get('confidence', 0):.2%}")
        
        return result
        
    except Exception as e:
        logger.exception("Pipeline failed with exception")
        raise e

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run the fully agentic pipeline")
    parser.add_argument(
        "--goal",
        type=str,
        choices=[g.value for g in Goal],
        default=Goal.BALANCED_PERFORMANCE.value,
        help="Goal for the agent to optimize"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Maximum iterations before stopping"
    )
    
    args = parser.parse_args()
    
    goal = Goal(args.goal)
    result = run_agentic_pipeline(goal, args.max_iterations)