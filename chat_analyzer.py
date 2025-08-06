#!/usr/bin/env python3
"""
chat_analyzer.py - Interactive chat interface for pipeline results analysis
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import re
from typing import Dict, List, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO

class PipelineChatAnalyzer:
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.data = {}
        self.context = {
            "last_query": None,
            "last_result": None,
            "session_start": datetime.now()
        }
        self.load_all_data()
        
    def load_all_data(self):
        """Load all available data files"""
        print("Loading pipeline data...")
        
        # Load insights
        insights_path = self.output_dir / "pipeline_insights.json"
        if insights_path.exists():
            with open(insights_path, 'r') as f:
                self.data['insights'] = json.load(f)
        
        # Load various data files
        file_mappings = {
            'ads': ['final_ads.parquet', 'full_joined_ads_data.parquet'],
            'clusters': ['clustered_queries.parquet'],
            'performance': ['cluster_performance_summary.parquet', 'performance_analysis_20250801_124909.parquet'],
            'enriched': ['enriched_trend_summaries.parquet'],
            'trends': ['cluster_summaries_langchain.parquet', 'trend_summaries.parquet']
        }
        
        for data_type, filenames in file_mappings.items():
            for filename in filenames:
                filepath = self.output_dir / filename
                if filepath.exists():
                    try:
                        self.data[data_type] = pd.read_parquet(filepath)
                        print(f"✓ Loaded {data_type}")
                        break
                    except Exception as e:
                        print(f"Could not load {filename}: {e}")
        
        print("Data loading complete\n")
    
    def process_query(self, query: str) -> str:
        """Process natural language queries about the data"""
        query_lower = query.lower()
        
        # Store context
        self.context["last_query"] = query
        
        # Route to appropriate handler
        if any(word in query_lower for word in ['how many', 'count', 'total', 'number']):
            return self.handle_count_query(query_lower)
        
        elif any(word in query_lower for word in ['performance', 'ctr', 'roas', 'metrics']):
            return self.handle_performance_query(query_lower)
        
        elif any(word in query_lower for word in ['best', 'top', 'highest', 'worst', 'lowest']):
            return self.handle_ranking_query(query_lower)
        
        elif any(word in query_lower for word in ['cluster', 'segment']):
            return self.handle_cluster_query(query_lower)
        
        elif any(word in query_lower for word in ['ad', 'ads', 'creative', 'headline']):
            return self.handle_ads_query(query_lower)
        
        elif any(word in query_lower for word in ['insight', 'summary', 'overview']):
            return self.handle_insights_query(query_lower)
        
        elif any(word in query_lower for word in ['recommend', 'suggestion', 'what should', 'next step']):
            return self.handle_recommendations_query(query_lower)
        
        elif any(word in query_lower for word in ['visualize', 'plot', 'chart', 'graph', 'show me']):
            return self.handle_visualization_query(query_lower)
        
        elif any(word in query_lower for word in ['help', 'what can', 'commands']):
            return self.show_help()
        
        else:
            return self.handle_general_query(query_lower)
    
    def handle_count_query(self, query: str) -> str:
        """Handle counting queries"""
        response = []
        
        if 'ad' in query:
            if 'ads' in self.data:
                total_ads = len(self.data['ads'])
                response.append(f"Total ads generated: {total_ads}")
                
                if 'cluster_id' in self.data['ads'].columns:
                    unique_clusters = self.data['ads']['cluster_id'].nunique()
                    response.append(f"Clusters with ads: {unique_clusters}")
                    avg_per_cluster = total_ads / unique_clusters
                    response.append(f"Average ads per cluster: {avg_per_cluster:.1f}")
                
                if 'brand' in query and 'brand_code' in self.data['ads'].columns:
                    brands = self.data['ads']['brand_code'].nunique()
                    response.append(f"Unique brands: {brands}")
        
        if 'cluster' in query:
            if 'clusters' in self.data:
                total_clusters = self.data['clusters']['cluster_id'].nunique()
                total_queries = len(self.data['clusters'])
                response.append(f"Total clusters: {total_clusters}")
                response.append(f"Total queries clustered: {total_queries:,}")
                avg_size = total_queries / total_clusters
                response.append(f"Average cluster size: {avg_size:.0f} queries")
        
        if 'performance' in query or 'segment' in query:
            if 'performance' in self.data:
                total_segments = len(self.data['performance'])
                response.append(f"Total performance segments tracked: {total_segments}")
        
        return "\n".join(response) if response else "I couldn't find count information for that query."
    
    def handle_performance_query(self, query: str) -> str:
        """Handle performance-related queries"""
        response = []
        
        if 'performance' not in self.data:
            return "No performance data available."
        
        perf = self.data['performance']
        
        if 'ctr' in query:
            if 'ctr' in perf.columns:
                avg_ctr = perf['ctr'].mean()
                median_ctr = perf['ctr'].median()
                response.append(f"CTR Metrics:")
                response.append(f"  • Average CTR: {avg_ctr:.2%}")
                response.append(f"  • Median CTR: {median_ctr:.2%}")
                response.append(f"  • CTR Range: {perf['ctr'].min():.2%} - {perf['ctr'].max():.2%}")
                
                if 'distribution' in query or 'breakdown' in query:
                    if 'ctr_flag' in perf.columns:
                        response.append(f"\nCTR Distribution:")
                        for flag, count in perf['ctr_flag'].value_counts().items():
                            response.append(f"  • {flag}: {count} ({count/len(perf):.1%})")
        
        if 'roas' in query:
            if 'roas' in perf.columns:
                avg_roas = perf['roas'].mean()
                median_roas = perf['roas'].median()
                response.append(f"\nROAS Metrics:")
                response.append(f"  • Average ROAS: {avg_roas:.2f}")
                response.append(f"  • Median ROAS: {median_roas:.2f}")
                response.append(f"  • ROAS Range: {perf['roas'].min():.2f} - {perf['roas'].max():.2f}")
                
                if 'distribution' in query or 'breakdown' in query:
                    if 'roas_flag' in perf.columns:
                        response.append(f"\nROAS Distribution:")
                        for flag, count in perf['roas_flag'].value_counts().items():
                            response.append(f"  • {flag}: {count} ({count/len(perf):.1%})")
        
        if not response and ('overall' in query or 'general' in query or len(query.split()) < 4):
            # General performance overview
            response.append("Overall Performance Summary:")
            if 'ctr' in perf.columns:
                response.append(f"  • Average CTR: {perf['ctr'].mean():.2%}")
            if 'roas' in perf.columns:
                response.append(f"  • Average ROAS: {perf['roas'].mean():.2f}")
            if 'ads_impressions' in perf.columns:
                response.append(f"  • Total Impressions: {perf['ads_impressions'].sum():,}")
        
        return "\n".join(response) if response else "Please specify what performance metric you'd like to know about (CTR, ROAS, etc.)"
    
    def handle_ranking_query(self, query: str) -> str:
        """Handle best/worst ranking queries"""
        response = []
        n = 5  # Default number of results
        
        # Extract number if specified
        numbers = re.findall(r'\d+', query)
        if numbers:
            n = min(int(numbers[0]), 20)  # Cap at 20
        
        if 'cluster' in query and 'performance' in self.data:
            perf = self.data['performance']
            
            if 'best' in query or 'top' in query or 'highest' in query:
                response.append(f"Top {n} Performing Clusters:")
                
                if 'ctr' in query and 'ctr' in perf.columns:
                    top_ctr = perf.nlargest(n, 'ctr')[['cluster_id', 'ctr', 'brand_code']]
                    for idx, row in top_ctr.iterrows():
                        response.append(f"  • Cluster {row['cluster_id']} ({row['brand_code']}): {row['ctr']:.2%} CTR")
                
                elif 'roas' in query and 'roas' in perf.columns:
                    top_roas = perf.nlargest(n, 'roas')[['cluster_id', 'roas', 'brand_code']]
                    for idx, row in top_roas.iterrows():
                        response.append(f"  • Cluster {row['cluster_id']} ({row['brand_code']}): {row['roas']:.2f} ROAS")
                
                else:  # Overall performance
                    if 'ctr' in perf.columns and 'roas' in perf.columns:
                        # Create composite score
                        perf['composite_score'] = (
                            perf['ctr'] / perf['ctr'].max() * 0.5 + 
                            perf['roas'] / perf['roas'].max() * 0.5
                        )
                        top_overall = perf.nlargest(n, 'composite_score')[['cluster_id', 'ctr', 'roas', 'brand_code']]
                        for idx, row in top_overall.iterrows():
                            response.append(f"  • Cluster {row['cluster_id']} ({row['brand_code']}): {row['ctr']:.2%} CTR, {row['roas']:.2f} ROAS")
            
            elif 'worst' in query or 'bottom' in query or 'lowest' in query:
                response.append(f"Bottom {n} Performing Clusters:")
                
                if 'ctr' in query and 'ctr' in perf.columns:
                    bottom_ctr = perf.nsmallest(n, 'ctr')[['cluster_id', 'ctr', 'brand_code']]
                    for idx, row in bottom_ctr.iterrows():
                        response.append(f"  • Cluster {row['cluster_id']} ({row['brand_code']}): {row['ctr']:.2%} CTR")
                
                elif 'roas' in query and 'roas' in perf.columns:
                    bottom_roas = perf.nsmallest(n, 'roas')[['cluster_id', 'roas', 'brand_code']]
                    for idx, row in bottom_roas.iterrows():
                        response.append(f"  • Cluster {row['cluster_id']} ({row['brand_code']}): {row['roas']:.2f} ROAS")
        
        if 'brand' in query and 'ads' in self.data:
            ads = self.data['ads']
            if 'brand_code' in ads.columns:
                brand_counts = ads['brand_code'].value_counts()
                
                if 'most' in query or 'top' in query:
                    response.append(f"\nTop {n} Brands by Ad Count:")
                    for brand, count in brand_counts.head(n).items():
                        response.append(f"  • {brand}: {count} ads")
                
                elif 'least' in query or 'bottom' in query:
                    response.append(f"\nBottom {n} Brands by Ad Count:")
                    for brand, count in brand_counts.tail(n).items():
                        response.append(f"  • {brand}: {count} ads")
        
        return "\n".join(response) if response else "Please specify what you'd like to rank (clusters, brands) and by what metric (CTR, ROAS)."
    
    def handle_cluster_query(self, query: str) -> str:
        """Handle cluster-specific queries"""
        response = []
        
        # Extract cluster ID if mentioned
        cluster_ids = re.findall(r'cluster\s*(\d+)', query)
        
        if cluster_ids:
            cluster_id = int(cluster_ids[0])
            response.append(f"Information for Cluster {cluster_id}:")
            
            # Cluster size
            if 'clusters' in self.data:
                cluster_data = self.data['clusters'][self.data['clusters']['cluster_id'] == cluster_id]
                response.append(f"  • Size: {len(cluster_data)} queries")
                
                if 'brand_code' in cluster_data.columns:
                    brands = cluster_data['brand_code'].value_counts()
                    response.append(f"  • Brands: {', '.join(brands.index[:3])}")
            
            # Performance
            if 'performance' in self.data:
                perf = self.data['performance']
                cluster_perf = perf[perf['cluster_id'] == cluster_id]
                
                if not cluster_perf.empty:
                    if 'ctr' in cluster_perf.columns:
                        avg_ctr = cluster_perf['ctr'].mean()
                        response.append(f"  • Average CTR: {avg_ctr:.2%}")
                    
                    if 'roas' in cluster_perf.columns:
                        avg_roas = cluster_perf['roas'].mean()
                        response.append(f"  • Average ROAS: {avg_roas:.2f}")
            
            # Ads
            if 'ads' in self.data:
                cluster_ads = self.data['ads'][self.data['ads']['cluster_id'] == cluster_id]
                response.append(f"  • Ads generated: {len(cluster_ads)}")
                
                if 'headline' in cluster_ads.columns and len(cluster_ads) > 0:
                    response.append(f"  • Sample headline: \"{cluster_ads.iloc[0]['headline']}\"")
        
        else:
            # General cluster information
            if 'clusters' in self.data:
                clusters = self.data['clusters']
                cluster_sizes = clusters.groupby('cluster_id').size()
                
                response.append("Cluster Overview:")
                response.append(f"  • Total clusters: {len(cluster_sizes)}")
                response.append(f"  • Average size: {cluster_sizes.mean():.0f} queries")
                response.append(f"  • Largest cluster: {cluster_sizes.max()} queries (Cluster {cluster_sizes.idxmax()})")
                response.append(f"  • Smallest cluster: {cluster_sizes.min()} queries (Cluster {cluster_sizes.idxmin()})")
        
        return "\n".join(response) if response else "No cluster information found. Try asking about a specific cluster (e.g., 'tell me about cluster 1')."
    
    def handle_ads_query(self, query: str) -> str:
        """Handle ads-related queries"""
        response = []
        
        if 'ads' not in self.data:
            return "No ads data available."
        
        ads = self.data['ads']
        
        if 'example' in query or 'sample' in query or 'show' in query:
            n = 3
            if 'headline' in ads.columns:
                response.append("Sample Headlines:")
                for idx, headline in enumerate(ads['headline'].head(n)):
                    response.append(f"  {idx+1}. \"{headline}\"")
            
            if 'description' in query and 'ad_copy' in ads.columns:
                response.append("\nSample Ad Copy:")
                for idx, copy in enumerate(ads['ad_copy'].head(n)):
                    response.append(f"  {idx+1}. \"{copy[:100]}...\"")
        
        elif 'length' in query or 'character' in query:
            if 'headline' in ads.columns:
                headline_lengths = ads['headline'].str.len()
                response.append("Headline Lengths:")
                response.append(f"  • Average: {headline_lengths.mean():.1f} characters")
                response.append(f"  • Range: {headline_lengths.min()}-{headline_lengths.max()} characters")
            
            if 'ad_copy' in ads.columns:
                copy_lengths = ads['ad_copy'].str.len()
                response.append("\nAd Copy Lengths:")
                response.append(f"  • Average: {copy_lengths.mean():.1f} characters")
                response.append(f"  • Range: {copy_lengths.min()}-{copy_lengths.max()} characters")
        
        elif 'distribution' in query or 'breakdown' in query:
            response.append("Ads Distribution:")
            response.append(f"  • Total ads: {len(ads)}")
            
            if 'cluster_id' in ads.columns:
                ads_per_cluster = ads.groupby('cluster_id').size()
                response.append(f"  • Clusters with ads: {len(ads_per_cluster)}")
                response.append(f"  • Ads per cluster: {ads_per_cluster.min()}-{ads_per_cluster.max()} (avg: {ads_per_cluster.mean():.1f})")
            
            if 'brand_code' in ads.columns:
                top_brands = ads['brand_code'].value_counts().head(5)
                response.append("\nTop brands by ad count:")
                for brand, count in top_brands.items():
                    response.append(f"  • {brand}: {count} ads")
        
        return "\n".join(response) if response else "Please specify what you'd like to know about the ads (examples, length, distribution, etc.)."
    
    def handle_insights_query(self, query: str) -> str:
        """Handle insights and summary queries"""
        response = []
        
        if 'insights' in self.data:
            insights = self.data['insights']
            
            if 'execution' in query or 'summary' in query:
                if 'execution_summary' in insights:
                    summary = insights['execution_summary']
                    response.append("Execution Summary:")
                    response.append(f"  • Goal: {summary.get('goal', 'N/A')}")
                    response.append(f"  • Total time: {summary.get('total_time', 0):.1f}s")
                    response.append(f"  • Iterations: {summary.get('total_iterations', 0)}")
                    response.append(f"  • Confidence: {summary.get('confidence', 0):.0%}")
            
            if 'quality' in query:
                if 'quality_metrics' in insights:
                    response.append("\nQuality Metrics:")
                    for metric, value in insights['quality_metrics'].items():
                        if isinstance(value, (int, float)):
                            response.append(f"  • {metric}: {value:.2%}" if value <= 1 else f"  • {metric}: {value}")
            
            if 'discovered' in query or 'findings' in query:
                if 'insights_discovered' in insights:
                    response.append("\nKey Findings:")
                    for finding in insights['insights_discovered'][-5:]:  # Last 5
                        response.append(f"  • {finding}")
        
        else:
            response.append("Quick Summary from Available Data:")
            
            if 'ads' in self.data:
                response.append(f"  • Total ads: {len(self.data['ads'])}")
            
            if 'clusters' in self.data:
                response.append(f"  • Total clusters: {self.data['clusters']['cluster_id'].nunique()}")
            
            if 'performance' in self.data:
                perf = self.data['performance']
                if 'ctr' in perf.columns:
                    response.append(f"  • Average CTR: {perf['ctr'].mean():.2%}")
                if 'roas' in perf.columns:
                    response.append(f"  • Average ROAS: {perf['roas'].mean():.2f}")
        
        return "\n".join(response) if response else "No insights data available."
    
    def handle_recommendations_query(self, query: str) -> str:
        """Generate recommendations based on the data"""
        response = ["Recommendations Based on Analysis:\n"]
        
        recommendations = []
        
        # Performance-based recommendations
        if 'performance' in self.data:
            perf = self.data['performance']
            
            if 'ctr' in perf.columns:
                low_ctr = perf[perf['ctr'] < perf['ctr'].quantile(0.25)]
                if len(low_ctr) > 0:
                    recommendations.append(
                        f"Optimize {len(low_ctr)} low-CTR segments (CTR < {perf['ctr'].quantile(0.25):.2%})"
                    )
                
                high_ctr_low_impressions = perf[
                    (perf['ctr'] > perf['ctr'].quantile(0.75)) & 
                    (perf.get('ads_impressions', 0) < perf.get('ads_impressions', pd.Series([0])).quantile(0.5))
                ]
                if len(high_ctr_low_impressions) > 0:
                    recommendations.append(
                        f"Scale budget for {len(high_ctr_low_impressions)} high-CTR segments with low impressions"
                    )
            
            if 'roas' in perf.columns:
                high_roas = perf[perf['roas'] > perf['roas'].quantile(0.8)]
                if len(high_roas) > 0:
                    recommendations.append(
                        f"Increase investment in {len(high_roas)} high-ROAS segments (ROAS > {perf['roas'].quantile(0.8):.2f})"
                    )
                
                negative_roas = perf[perf['roas'] < 0]
                if len(negative_roas) > 0:
                    recommendations.append(
                        f"Review or pause {len(negative_roas)} segments with negative ROAS"
                    )
        
        # Coverage recommendations
        if 'clusters' in self.data and 'ads' in self.data:
            all_clusters = set(self.data['clusters']['cluster_id'].unique())
            clusters_with_ads = set(self.data['ads']['cluster_id'].unique()) if 'cluster_id' in self.data['ads'].columns else set()
            missing = all_clusters - clusters_with_ads
            
            if missing:
                recommendations.append(
                    f"Create ads for {len(missing)} clusters without coverage"
                )
        
        # Ad quality recommendations
        if 'ads' in self.data:
            ads = self.data['ads']
            if 'headline' in ads.columns:
                short_headlines = ads[ads['headline'].str.len() < 30]
                if len(short_headlines) > 0:
                    recommendations.append(
                        f"Expand {len(short_headlines)} headlines that are under 30 characters"
                    )
        
        # Priority order
        if 'next' in query or 'first' in query or 'priority' in query:
            response.append("Priority Actions:")
            for i, rec in enumerate(recommendations[:3], 1):
                response.append(f"{i}. {rec}")
        else:
            response.extend(recommendations)
        
        if not recommendations:
            response.append("Your pipeline results look good! Consider:")
            response.append("  • A/B testing the generated ads")
            response.append("  • Monitoring performance over the next week")
            response.append("  • Running the pipeline again with a different goal")
        
        return "\n".join(response)
    
    def handle_visualization_query(self, query: str) -> str:
        """Handle visualization requests"""
        if 'performance' not in self.data:
            return "No performance data available for visualization."
        
        perf = self.data['performance']
        
        plt.figure(figsize=(10, 6))
        
        if 'distribution' in query:
            if 'ctr' in query and 'ctr' in perf.columns:
                plt.hist(perf['ctr'], bins=30, edgecolor='black')
                plt.xlabel('CTR')
                plt.ylabel('Count')
                plt.title('CTR Distribution')
            elif 'roas' in query and 'roas' in perf.columns:
                plt.hist(perf['roas'], bins=30, edgecolor='black')
                plt.xlabel('ROAS')
                plt.ylabel('Count')
                plt.title('ROAS Distribution')
        
        elif 'scatter' in query or 'correlation' in query:
            if 'ctr' in perf.columns and 'roas' in perf.columns:
                plt.scatter(perf['ctr'], perf['roas'], alpha=0.6)
                plt.xlabel('CTR')
                plt.ylabel('ROAS')
                plt.title('CTR vs ROAS Correlation')
        
        elif 'top' in query or 'best' in query:
            if 'ctr' in perf.columns:
                top_10 = perf.nlargest(10, 'ctr')
                plt.bar(range(len(top_10)), top_10['ctr'])
                plt.xlabel('Cluster Rank')
                plt.ylabel('CTR')
                plt.title('Top 10 Clusters by CTR')
        
        else:
            # Default: performance overview
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            if 'ctr' in perf.columns:
                axes[0].hist(perf['ctr'], bins=20, edgecolor='black')
                axes[0].set_xlabel('CTR')
                axes[0].set_ylabel('Count')
                axes[0].set_title('CTR Distribution')
            
            if 'roas' in perf.columns:
                axes[1].hist(perf['roas'], bins=20, edgecolor='black')
                axes[1].set_xlabel('ROAS')
                axes[1].set_ylabel('Count')
                axes[1].set_title('ROAS Distribution')
        
        plt.tight_layout()
        
        # Save the plot
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plot_path = self.output_dir / f"chat_plot_{timestamp}.png"
        plt.savefig(plot_path)
        plt.close()

        return f"Visualization saved to: {plot_path}\n\nThe plot shows {query}."

    def handle_general_query(self, query: str) -> str:
        """Handle general queries that don't fit other categories"""
        # Try to provide relevant information based on keywords
        response = []
        
        # Check for data availability questions
        if 'what' in query and 'have' in query:
            response.append("Available Data:")
            for data_type, data in self.data.items():
                if isinstance(data, pd.DataFrame):
                    response.append(f"  • {data_type}: {len(data)} records")
                elif isinstance(data, dict):
                    response.append(f"  • {data_type}: loaded")
        
        # Pipeline status
        elif 'status' in query or 'complete' in query or 'success' in query:
            if 'insights' in self.data:
                insights = self.data['insights']
                if 'execution_summary' in insights:
                    response.append("Pipeline Status: Complete")
                    response.append(f"  • Goal: {insights['execution_summary'].get('goal', 'N/A')}")
                    response.append(f"  • Duration: {insights['execution_summary'].get('total_time', 0):.1f}s")
                    response.append(f"  • Success: Yes")
        
        # Default response if nothing matches
        if not response:
            response.append("I'm not sure how to answer that. Try asking about:")
            response.append("  • Performance metrics (CTR, ROAS)")
            response.append("  • Cluster information")
            response.append("  • Ad details and examples")
            response.append("  • Recommendations and next steps")
            response.append("  • Visualizations of the data")
            response.append("\nType 'help' for more examples.")
        
        return "\n".join(response)
    
    def show_help(self) -> str:
        """Show help information"""
        help_text = """
 Pipeline Chat Analyzer - Help

I can help you understand your pipeline results. Try asking:

 **Performance Queries:**
  • "What's the average CTR?"
  • "Show me ROAS performance"
  • "What's the CTR distribution?"

 **Ranking Queries:**
  • "Show me the top 5 clusters by CTR"
  • "What are the worst performing segments?"
  • "Which brands have the most ads?"

 **Ads Queries:**
  • "Show me example headlines"
  • "How many ads were generated?"
  • "What's the average headline length?"

 **Cluster Queries:**
  • "Tell me about cluster 1"
  • "How many clusters are there?"
  • "What's the average cluster size?"

 **Insights & Recommendations:**
  • "What insights were discovered?"
  • "What should I do next?"
  • "Give me recommendations"

 **Visualizations:**
  • "Show me a CTR distribution plot"
  • "Visualize CTR vs ROAS correlation"
  • "Plot the top performing clusters"

Type 'exit' or 'quit' to end the session.
"""
        return help_text


def run_chat():
    """Run the interactive chat interface"""
    print("Pipeline Results Chat Analyzer")
    print("=" * 60)
    print("Ask me anything about your pipeline results!")
    print("Type 'help' for examples or 'exit' to quit.\n")
    
    analyzer = PipelineChatAnalyzer()
    
    while True:
        try:
            # Get user input
            query = input("\nYou: ").strip()
            
            # Check for exit
            if query.lower() in ['exit', 'quit', 'bye', 'q']:
                print("\nThanks for using the Pipeline Chat Analyzer! Goodbye!")
                break
            
            # Process query
            response = analyzer.process_query(query)
            
            # Display response
            print(f"\nAssistant: {response}")
            
        except KeyboardInterrupt:
            print("\n\nChat session ended. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try rephrasing your question.")


if __name__ == "__main__":
    run_chat()