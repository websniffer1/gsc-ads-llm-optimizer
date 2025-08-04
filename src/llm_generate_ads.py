import os
import json
import re
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

# --------------------------
# Load API keys from connections.toml
# --------------------------
def load_api_keys():
    import toml
    config_path = Path(__file__).parent.parent / "connections.toml"
    if not config_path.exists():
        raise FileNotFoundError(f"{config_path} not found.")
    config = toml.load(config_path)
    return (
        config.get("claude", {}).get("api_key"),
        config.get("gemini", {}).get("api_key2")
    )

claude_key, gemini_key = load_api_keys()

claude_model = ChatAnthropic(
    model="claude-3-haiku-20240307",
    anthropic_api_key=claude_key
) if claude_key else None

gemini_model = ChatGoogleGenerativeAI(
    model="gemini-pro",
    google_api_key=gemini_key
) if gemini_key else None

# --------------------------
# Prompt Tools
# --------------------------
def clean_queries(queries, max_queries=100):  # Increased from 25 to 100
    """Clean and deduplicate queries, returning up to max_queries."""
    unique_cleaned = list(dict.fromkeys(
        q.strip().lower()
        for q in queries
        if isinstance(q, str) and q.strip()
    ))
    return unique_cleaned[:max_queries]

def get_brand_tone(brand_code):
    return {
        "1md": "scientific, trustworthy, benefit-oriented",
        "lc": "holistic, gentle, approachable",
        "tru": "luxurious, empowering, self-care focused",
        "ee": "direct, energetic, results-driven"
    }.get(brand_code.lower(), "professional and clear")

def build_prompt(queries, brand_code, ctr, roas, ctr_flag=None, roas_flag=None):
    """Enhanced prompt with performance insights."""
    # Show first 50 queries to avoid token limits
    formatted_queries = "\n".join(f"- {q}" for q in queries[:50])
    tone = get_brand_tone(brand_code)
    
    # Add performance insights based on flags
    perf_insights = ""
    if ctr_flag == 'high':
        perf_insights += "- Strong CTR performance - emphasize what's working\n"
    elif ctr_flag == 'low':
        perf_insights += "- Low CTR - focus on more compelling headlines and clear value propositions\n"
    else:  # medium
        perf_insights += "- Average CTR - test new angles while maintaining current approach\n"
    
    if roas_flag == 'high':
        perf_insights += "- Excellent ROAS - highlight premium value and benefits\n"
    elif roas_flag == 'low':
        perf_insights += "- Low ROAS - emphasize urgency, deals, and immediate value\n"
    else:  # medium
        perf_insights += "- Average ROAS - balance value messaging with clear CTAs\n"
    
    # Build the complete prompt
    return f"""
You are a Google Ads expert creating ad copy for a health & wellness brand.

Brand: {brand_code.upper()}
Brand Voice: {tone}

Historical Performance:
- CTR: {ctr:.3f}% ({ctr_flag} for this brand)
- ROAS: {roas:.2f}x ({roas_flag} for this brand)

Performance Insights:
{perf_insights}

Search Queries ({len(queries)} total, showing first 50):
{formatted_queries}

Create ad copy that:
1. Addresses the search intent shown in these queries
2. Uses the brand voice consistently  
3. Improves upon historical performance metrics
4. Includes relevant keywords from the queries

For {ctr_flag} CTR, focus on: {'eye-catching headlines' if ctr_flag == 'low' else 'maintaining successful messaging'}
For {roas_flag} ROAS, focus on: {'value and urgency' if roas_flag == 'low' else 'premium positioning'}

Respond ONLY with a JSON object:
{{
  "ad_group_name": "string",
  "headlines": ["string1", "string2", "string3"],
  "description": "string (80 chars max)",
  "negatives": ["string1", "string2"]
}}""".strip()

def extract_json(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as e:
            print("JSON decode error:", e)
    return None

def call_model(prompt: str):
    message = HumanMessage(content=prompt)

    if claude_model:
        try:
            response = claude_model.invoke([message])
            return extract_json(response.content)
        except Exception as e:
            print("Claude failed:", e)

    if gemini_model:
        try:
            response = gemini_model.invoke([message])
            return extract_json(response.content)
        except Exception as e:
            print("Gemini failed:", e)

    return None

# --------------------------
# Main LangGraph Function
# --------------------------
def generate_ads_for_clusters(df: pd.DataFrame) -> pd.DataFrame:
    required = {"cluster_id", "normalized_query", "brand_code", "ctr", "roas", "ctr_flag", "roas_flag"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    outputs = []
    
    # Check if we have all_queries column
    has_all_queries = 'all_queries' in df.columns
    if has_all_queries:
        print(f"Found 'all_queries' column")
    else:
        print("No 'all_queries' column found - using normalized_query only")
    
    # Group by cluster_id
    clusters = df.groupby("cluster_id")
    
    for cluster_id, cluster_group in tqdm(clusters, desc="Generating ad copy"):
        # Process each brand in the cluster
        brands_in_cluster = cluster_group.groupby("brand_code")
        
        for brand_code, brand_group in brands_in_cluster:
            # Collect queries for this brand-cluster combination
            all_queries = []
            
            if has_all_queries:
                # Safely extract queries from all_queries column
                for idx, row in brand_group.iterrows():
                    try:
                        # Get the value from all_queries column
                        queries_value = row['all_queries']
                        
                        # Check if it's not null (handle various null types)
                        if queries_value is not None and not (isinstance(queries_value, float) and np.isnan(queries_value)):
                            if isinstance(queries_value, list):
                                all_queries.extend(queries_value)
                            elif isinstance(queries_value, (np.ndarray, pd.Series)):
                                all_queries.extend(queries_value.tolist())
                            elif isinstance(queries_value, str):
                                # Might be a string representation of a list
                                all_queries.append(queries_value)
                    except Exception as e:
                        print(f"Error processing all_queries for row {idx}: {e}")
                        continue
            
            # If no queries from all_queries, use normalized_query
            if not all_queries:
                # Filter for valid normalized queries
                valid_queries = brand_group["normalized_query"].dropna()
                all_queries = [q for q in valid_queries if isinstance(q, str) and q.strip()]
            
            # Clean and deduplicate - increased limit to 100
            all_queries = clean_queries(all_queries, max_queries=100)
            
            if not all_queries:
                print(f"Skipped cluster {cluster_id}, brand {brand_code}: No valid queries")
                continue
            
            # Skip if no performance data
            if brand_group["ctr"].isna().all() and brand_group["roas"].isna().all():
                print(f"Skipped cluster {cluster_id}, brand {brand_code}: No performance data")
                continue
            
            # Calculate metrics
            ctr = brand_group["ctr"].mean() if brand_group["ctr"].notna().any() else 0.0
            roas = brand_group["roas"].mean() if brand_group["roas"].notna().any() else 0.0
            
            # Get performance flags - use mode (most common) or first value
            ctr_flags = brand_group["ctr_flag"].dropna()
            roas_flags = brand_group["roas_flag"].dropna()
            
            # Try to get the most common flag value
            if len(ctr_flags) > 0:
                ctr_flag = ctr_flags.mode()[0] if len(ctr_flags.mode()) > 0 else ctr_flags.iloc[0]
            else:
                ctr_flag = "unknown"
                
            if len(roas_flags) > 0:
                roas_flag = roas_flags.mode()[0] if len(roas_flags.mode()) > 0 else roas_flags.iloc[0]
            else:
                roas_flag = "unknown"
            
            # Log processing info with color coding for performance
            perf_indicator = ""
            if ctr_flag == 'high' and roas_flag == 'high':
                perf_indicator = "⭐"  # Star performer
            elif ctr_flag == 'high' or roas_flag == 'high':
                perf_indicator = "📈"  # Good performer
            elif ctr_flag == 'low' and roas_flag == 'low':
                perf_indicator = "⚠️"   # Needs improvement
            
            print(f"{perf_indicator} Processing cluster {cluster_id}, brand {brand_code}: "
                  f"{len(all_queries)} queries, CTR={ctr:.4f} ({ctr_flag}), ROAS={roas:.4f} ({roas_flag})")
            
            # Generate ad copy with enhanced prompt
            prompt = build_prompt(all_queries, brand_code, ctr, roas, ctr_flag, roas_flag)
            result = call_model(prompt)
            
            if result and isinstance(result, dict) and result.get("ad_group_name"):
                result.update({
                    "cluster_id": cluster_id,
                    "brand_code": brand_code,
                    "ctr": ctr,
                    "roas": roas,
                    "ctr_flag": ctr_flag,
                    "roas_flag": roas_flag,
                    "queries_used": len(all_queries),
                    "sample_queries": all_queries[:5]  # Store first 5 for reference
                })
                outputs.append(result)
                print(f"✓ Generated ads for cluster {cluster_id}, brand {brand_code} using {len(all_queries)} queries")
            else:
                print(f"✗ Failed to generate ads for cluster {cluster_id}, brand {brand_code}")
    
    # Create output dataframe
    output_df = pd.DataFrame(outputs)
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    if not output_df.empty:
        # Convert sample_queries list to string for CSV compatibility
        if 'sample_queries' in output_df.columns:
            output_df['sample_queries'] = output_df['sample_queries'].apply(
                lambda x: ', '.join(x[:3]) if isinstance(x, list) else str(x)
            )
        
        output_df.to_parquet(output_dir / "llm_ad_recommendations.parquet", index=False)
        output_df.to_csv(output_dir / "llm_ad_recommendations.csv", index=False)
        
        print(f"\n{'='*60}")
        print(f"✓ Successfully generated {len(output_df)} ad recommendations")
        print(f"{'='*60}")
        print(f"Ads by brand: {output_df.groupby('brand_code').size().to_dict()}")
        print(f"Average queries used: {output_df['queries_used'].mean():.1f}")
        print(f"Query range: {output_df['queries_used'].min()} - {output_df['queries_used'].max()}")
        
        # Performance summary
        print(f"\nPerformance Distribution:")
        print(f"CTR flags: {output_df['ctr_flag'].value_counts().to_dict()}")
        print(f"ROAS flags: {output_df['roas_flag'].value_counts().to_dict()}")
        
        # Identify top performers
        top_performers = output_df[(output_df['ctr_flag'] == 'high') & (output_df['roas_flag'] == 'high')]
        if len(top_performers) > 0:
            print(f"\n⭐ {len(top_performers)} Top Performing Segments (High CTR & ROAS):")
            for _, row in top_performers.iterrows():
                print(f"   - Cluster {row['cluster_id']}, Brand {row['brand_code']}: {row['ad_group_name']}")
    else:
        print("\n✗ Warning: No ads were generated for any cluster")
    
    return output_df