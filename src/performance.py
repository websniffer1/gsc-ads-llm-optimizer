import pandas as pd
import numpy as np
import logging
import snowflake.connector
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LangGraphPipeline")

try:
    from config import (
        SNOWFLAKE_USER,
        SNOWFLAKE_PASSWORD,
        SNOWFLAKE_ACCOUNT,
        SNOWFLAKE_WAREHOUSE,
        SNOWFLAKE_DATABASE,
        SNOWFLAKE_SCHEMA,
    )
except ImportError:
    logger.error("Missing `config.py` with Snowflake credentials.")
    raise

def fetch_data():
    """Fetch data from Snowflake."""
    conn = snowflake.connector.connect(
        user=SNOWFLAKE_USER,
        password=SNOWFLAKE_PASSWORD,
        account=SNOWFLAKE_ACCOUNT,
        warehouse=SNOWFLAKE_WAREHOUSE,
        database=SNOWFLAKE_DATABASE,
        schema=SNOWFLAKE_SCHEMA
    )
    query = "SELECT * FROM CORE.SANDBOX.JOINED_GSC_ADS"
    df = pd.read_sql(query, conn)
    conn.close()
    df.columns = df.columns.str.lower()
    return df

def recalculate_flags_percentile(df):
    """Recalculate flags using percentile approach."""
    for brand in df['brand_code'].unique():
        brand_mask = df['brand_code'] == brand
        brand_data = df[brand_mask]
        
        # CTR flags
        if 'ctr' in df.columns:
            ctr_values = brand_data['ctr'][brand_data['ctr'] > 0]
            if len(ctr_values) >= 3:
                p33 = ctr_values.quantile(0.33)
                p67 = ctr_values.quantile(0.67)
                
                df.loc[brand_mask & (df['ctr'] <= p33), 'ctr_flag'] = 'low'
                df.loc[brand_mask & (df['ctr'] > p33) & (df['ctr'] <= p67), 'ctr_flag'] = 'medium'
                df.loc[brand_mask & (df['ctr'] > p67), 'ctr_flag'] = 'high'
            elif len(ctr_values) > 0:
                # If less than 3 values, use median
                median_ctr = ctr_values.median()
                df.loc[brand_mask & (df['ctr'] < median_ctr), 'ctr_flag'] = 'low'
                df.loc[brand_mask & (df['ctr'] >= median_ctr), 'ctr_flag'] = 'high'
        
        # ROAS flags
        if 'roas' in df.columns:
            roas_values = brand_data['roas'][brand_data['roas'] > 0]
            if len(roas_values) >= 3:
                p33 = roas_values.quantile(0.33)
                p67 = roas_values.quantile(0.67)
                
                df.loc[brand_mask & (df['roas'] <= p33), 'roas_flag'] = 'low'
                df.loc[brand_mask & (df['roas'] > p33) & (df['roas'] <= p67), 'roas_flag'] = 'medium'
                df.loc[brand_mask & (df['roas'] > p67), 'roas_flag'] = 'high'
            elif len(roas_values) > 0:
                # If less than 3 values, use median
                median_roas = roas_values.median()
                df.loc[brand_mask & (df['roas'] < median_roas), 'roas_flag'] = 'low'
                df.loc[brand_mask & (df['roas'] >= median_roas), 'roas_flag'] = 'high'
    
    return df

def compute_metrics(df):
    """Compute CTR, ROAS lift, and performance tiers."""
    df.columns = df.columns.str.lower()

    # Ensure numeric conversion for key columns
    numeric_cols = ['ads_clicks', 'ads_impressions', 'ads_conversions', 'ads_cost_usd']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Compute metrics
    df['ctr'] = df['ads_clicks'] / df['ads_impressions'].replace(0, pd.NA)
    df['roas'] = df['ads_conversions'] / df['ads_cost_usd'].replace(0, pd.NA)

    # Ensure required columns exist
    required = ['brand_code', 'ctr', 'roas']
    missing = [col for col in required if col not in df.columns]
    if missing:
        print("Available columns:", df.columns.tolist())
        raise KeyError(f"Missing columns in compute_metrics: {missing}")

    # Compute lift vs rolling averages (if columns exist)
    if 'cvr_30d_avg' in df.columns:
        df['ctr_lift_vs_avg'] = df['ctr'] - df['cvr_30d_avg']
    if 'roas_90d_avg' in df.columns:
        df['roas_lift_vs_avg'] = df['roas'] - df['roas_90d_avg']

    # Filter for valid rows before computing brand-level averages
    # Only include rows with positive, non-zero ROAS and CTR
    filtered = df[(df['roas'].notna()) & (df['roas'] > 0) & 
                  (df['ctr'].notna()) & (df['ctr'] > 0)]
    
    print(f"\n[DEBUG] Total rows: {len(df)}, Valid rows for averaging: {len(filtered)}")

    # Compute brand averages from valid data only
    brand_avgs = filtered.groupby('brand_code')[['ctr', 'roas']].agg(['mean', 'std', 'count'])
    brand_avgs.columns = ['_'.join(col).strip() for col in brand_avgs.columns.values]
    brand_avgs = brand_avgs.rename(columns={
        'ctr_mean': 'brand_avg_ctr',
        'roas_mean': 'brand_avg_roas',
        'ctr_std': 'brand_std_ctr',
        'roas_std': 'brand_std_roas',
        'ctr_count': 'brand_ctr_count',
        'roas_count': 'brand_roas_count'
    })
    
    print("\n[ROAS Debug] Brand statistics:")
    print(brand_avgs[['brand_avg_roas', 'brand_std_roas', 'brand_roas_count']].head())

    # Merge brand averages back to main dataframe
    df = df.merge(brand_avgs, on='brand_code', how='left')
    
    # Debug: Check if merge worked
    print(f"\n[DEBUG] After merge - rows with brand_avg_roas: {df['brand_avg_roas'].notna().sum()}")
    print(f"[DEBUG] Unique brands in main df: {df['brand_code'].nunique()}")
    print(f"[DEBUG] Unique brands with averages: {len(brand_avgs)}")
    
    # Check for any brand code mismatches
    missing_brands = set(df['brand_code'].unique()) - set(brand_avgs.index)
    if missing_brands:
        print(f"[DEBUG] Brands without averages: {missing_brands}")

    # For brands without enough valid data, use overall averages as fallback
    overall_avg_ctr = filtered['ctr'].mean() if len(filtered) > 0 else 0
    overall_avg_roas = filtered['roas'].mean() if len(filtered) > 0 else 0
    
    print(f"\n[DEBUG] Overall averages - CTR: {overall_avg_ctr:.4f}, ROAS: {overall_avg_roas:.4f}")
    
    # Fill missing brand averages with overall averages
    df['brand_avg_ctr'] = df['brand_avg_ctr'].fillna(overall_avg_ctr)
    df['brand_avg_roas'] = df['brand_avg_roas'].fillna(overall_avg_roas)
    
    # Compute lift vs brand average
    df['ctr_lift_vs_brand'] = df['ctr'] - df['brand_avg_ctr']
    df['roas_lift_vs_brand'] = df['roas'] - df['brand_avg_roas']

    # Print sample data to check values
    print("\n[DEBUG] Sample ROAS data before flagging:")
    sample = df[df['roas'].notna() & (df['roas'] > 0)][['brand_code', 'roas', 'brand_avg_roas', 'roas_lift_vs_brand']].head(10)
    print(sample)

    def flag_tier_percentile(metric, brand_code, all_data, metric_col):
        """
        Flag performance tier using percentile-based approach.
        This ensures a good distribution of low/medium/high.
        """
        if pd.isna(metric) or metric <= 0:
            return 'low'
        
        # Get brand data
        brand_data = all_data[all_data['brand_code'] == brand_code][metric_col]
        brand_data = brand_data[brand_data > 0]  # Only positive values
        
        if len(brand_data) < 3:
            # Too few data points, use simple logic
            if len(brand_data) == 0:
                return 'unknown'
            median = brand_data.median()
            return 'high' if metric > median else 'low'
        
        # Calculate percentiles
        p33 = brand_data.quantile(0.33)
        p67 = brand_data.quantile(0.67)
        
        if metric <= p33:
            return 'low'
        elif metric >= p67:
            return 'high'
        else:
            return 'medium'

    # Apply percentile-based flagging
    df['ctr_flag'] = df.apply(
        lambda row: flag_tier_percentile(row['ctr'], row['brand_code'], df, 'ctr'), 
        axis=1
    )
    df['roas_flag'] = df.apply(
        lambda row: flag_tier_percentile(row['roas'], row['brand_code'], df, 'roas'), 
        axis=1
    )

    # Debug: Check flag distribution
    print("\n[DEBUG] ROAS flag distribution:")
    print(df['roas_flag'].value_counts())
    print("\n[DEBUG] CTR flag distribution:")
    print(df['ctr_flag'].value_counts())
    
    # Debug: Show distribution by brand
    print("\n[DEBUG] Flag distribution by brand:")
    flag_dist = df.groupby(['brand_code', 'ctr_flag']).size().unstack(fill_value=0)
    print("CTR flags by brand:")
    print(flag_dist)
    
    flag_dist_roas = df.groupby(['brand_code', 'roas_flag']).size().unstack(fill_value=0)
    print("\nROAS flags by brand:")
    print(flag_dist_roas)

    return df

def compute_performance():
    """Load pre-computed performance data or compute it from existing files."""
    
    # Check if we already have aggregated performance data
    perf_path = Path("output/query_performance.parquet")
    if perf_path.exists():
        logger.info(f"Loading existing performance data from {perf_path}")
        perf_df = pd.read_parquet(perf_path)
        
        # Recalculate flags using percentile method for better distribution
        logger.info("Recalculating performance flags using percentile method...")
        
        # Initialize flags if they don't exist
        if 'ctr_flag' not in perf_df.columns:
            perf_df['ctr_flag'] = 'medium'
        if 'roas_flag' not in perf_df.columns:
            perf_df['roas_flag'] = 'medium'
        
        perf_df = recalculate_flags_percentile(perf_df)
        
        # Log the new distribution
        logger.info(f"CTR flag distribution: {perf_df['ctr_flag'].value_counts().to_dict()}")
        logger.info(f"ROAS flag distribution: {perf_df['roas_flag'].value_counts().to_dict()}")
        
        # Save updated flags
        perf_df.to_parquet(perf_path, index=False)
        
        return perf_df
    
    # Check for other performance files in your output
    cluster_perf_path = Path("output/cluster_performance_summary.parquet")
    if cluster_perf_path.exists():
        logger.info(f"Loading cluster performance from {cluster_perf_path}")
        perf_df = pd.read_parquet(cluster_perf_path)
        
        # Ensure it has the required columns
        required_cols = ['cluster_id', 'brand_code', 'source', 'ctr', 'roas']
        if all(col in perf_df.columns for col in required_cols):
            # Initialize flags if they don't exist
            if 'ctr_flag' not in perf_df.columns:
                perf_df['ctr_flag'] = 'medium'
            if 'roas_flag' not in perf_df.columns:
                perf_df['roas_flag'] = 'medium'
                
            # Recalculate flags using percentile method
            perf_df = recalculate_flags_percentile(perf_df)
            
            if 'ads_impressions' not in perf_df.columns and 'impressions' in perf_df.columns:
                perf_df['ads_impressions'] = perf_df['impressions']
            
            return perf_df
    
    # If no pre-computed data exists, create dummy data for testing
    logger.warning("No performance data found. Creating dummy data for testing...")
    
    # Load clustered data to get cluster/brand combinations
    clustered_path = Path("output/clustered_queries.parquet")
    if not clustered_path.exists():
        raise FileNotFoundError("No clustered data found. Run clustering first.")
    
    clustered_df = pd.read_parquet(clustered_path)
    
    # Create dummy performance data with realistic distributions
    cluster_brand_combos = clustered_df.groupby(['cluster_id', 'brand_code']).size().reset_index()[['cluster_id', 'brand_code']]
    
    # Create entries for both ads and gsc sources
    perf_data = []
    np.random.seed(42)  # For reproducibility
    
    for _, row in cluster_brand_combos.iterrows():
        for source in ['ads', 'gsc']:
            # Create more realistic dummy data with variation by brand
            brand_multiplier = {'1md': 1.0, 'lc': 0.9, 'ee': 1.1, 'tru': 0.8}.get(row['brand_code'], 1.0)
            
            # Add some clusters with better performance
            cluster_multiplier = 1.5 if row['cluster_id'] in [0, 2] else 1.0
            
            base_ctr = np.random.uniform(0.05, 0.15) * brand_multiplier * cluster_multiplier
            base_roas = np.random.uniform(0.5, 4.0) * brand_multiplier * cluster_multiplier
            
            perf_data.append({
                'cluster_id': row['cluster_id'],
                'brand_code': row['brand_code'],
                'source': source,
                'ads_impressions': np.random.randint(1000, 10000),
                'ctr': base_ctr * np.random.uniform(0.5, 2.0),  # Add variation
                'roas': base_roas * np.random.uniform(0.5, 2.0),  # Add variation
                'ctr_flag': 'medium',  # Will be recalculated
                'roas_flag': 'medium'   # Will be recalculated
            })
    
    perf_df = pd.DataFrame(perf_data)
    
    # Apply percentile-based flags
    perf_df = recalculate_flags_percentile(perf_df)
    
    # Save for future use
    perf_df.to_parquet("output/query_performance.parquet", index=False)
    perf_df.to_csv("output/query_performance.csv", index=False)
    
    logger.info(f"Created dummy performance data with {len(perf_df)} rows")
    logger.info(f"CTR flag distribution: {perf_df['ctr_flag'].value_counts().to_dict()}")
    logger.info(f"ROAS flag distribution: {perf_df['roas_flag'].value_counts().to_dict()}")
    
    return perf_df