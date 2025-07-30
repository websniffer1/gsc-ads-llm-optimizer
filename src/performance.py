import pandas as pd
import snowflake.connector
from config import (
    SNOWFLAKE_USER,
    SNOWFLAKE_PASSWORD,
    SNOWFLAKE_ACCOUNT,
    SNOWFLAKE_WAREHOUSE,
    SNOWFLAKE_DATABASE,
    SNOWFLAKE_SCHEMA,
)

def fetch_data():
    """Fetch data from Snowflake table."""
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
    return df

def compute_metrics(df):
    """Compute CTR, ROAS lift, and performance tiers."""
    df.columns = df.columns.str.lower()
    df['ctr'] = df['ads_clicks'] / df['ads_impressions'].replace(0, pd.NA)
    df['roas'] = df['ads_conversions'] / df['ads_cost_usd'].replace(0, pd.NA)

    # Compute rolling baseline
    df['ctr_lift_vs_avg'] = df['ctr'] - df['cvr_30d_avg']
    df['roas_lift_vs_avg'] = df['roas'] - df['roas_90d_avg']

    # Compute brand-level averages
    brand_avgs = df.groupby('brand_code')[['ctr', 'roas']].mean().rename(
        columns={'ctr': 'brand_avg_ctr', 'roas': 'brand_avg_roas'}
    )
    df = df.merge(brand_avgs, on='brand_code', how='left')

    # Compute lift vs brand average
    df['ctr_lift_vs_brand'] = df['ctr'] - df['brand_avg_ctr']
    df['roas_lift_vs_brand'] = df['roas'] - df['brand_avg_roas']

    # Performance flags
    def flag_tier(metric, avg):
        if pd.isna(metric) or pd.isna(avg):
            return 'unknown'
        lift = metric - avg
        if lift > 0.05:
            return 'high'
        elif lift < -0.05:
            return 'low'
        else:
            return 'average'

    df['ctr_flag'] = df.apply(lambda row: flag_tier(row['ctr'], row['brand_avg_ctr']), axis=1)
    df['roas_flag'] = df.apply(lambda row: flag_tier(row['roas'], row['brand_avg_roas']), axis=1)

    return df

def main():
    df = fetch_data()
    enriched_df = compute_metrics(df)
    enriched_df.to_parquet("output/performance_analysis.parquet", index=False)
    enriched_df.to_csv("output/performance_analysis.csv", index=False)
    print("Performance analysis saved.")

if __name__ == "__main__":
    main()
