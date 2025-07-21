import pandas as pd
df = pd.read_parquet("output/llm_ad_recommendations.parquet")
print(df.head())
