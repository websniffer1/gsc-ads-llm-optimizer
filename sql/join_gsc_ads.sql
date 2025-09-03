CREATE OR REPLACE TABLE CORE.SANDBOX.JOINED_GSC_ADS AS
WITH
-- ------------------------
-- Latest dim tables
-- ------------------------
deduped_ad_groups AS (
  SELECT
    resource_name,
    name AS adgroup,
    campaign_resource_name,
    ROW_NUMBER() OVER (PARTITION BY resource_name ORDER BY TO_DATE(__hevo_report_date, 'YYYY/MM/DD') DESC) AS rn
  FROM apis_hevo.api_connections.google_ads_ad_group
  WHERE TO_DATE(__hevo_report_date, 'YYYY/MM/DD') >= DATEADD(MONTH, -4, CURRENT_DATE())
  QUALIFY rn = 1
),
deduped_campaigns AS (
  SELECT
    resource_name,
    name AS campaign_name,
    ROW_NUMBER() OVER (PARTITION BY resource_name ORDER BY TO_DATE(__hevo_report_date, 'YYYY/MM/DD') DESC) AS rn
  FROM apis_hevo.api_connections.google_ads_campaign
  WHERE TO_DATE(__hevo_report_date, 'YYYY/MM/DD') >= DATEADD(MONTH, -4, CURRENT_DATE())
  QUALIFY rn = 1
),

-- ------------------------
-- ADS facts
-- ------------------------
ads_raw AS (
  SELECT
    LOWER(TRIM(search_term))                      AS normalized_query,
    TRY_TO_DATE(__hevo_report_date, 'YYYY/MM/DD') AS date,
    ad_group_resource_name,
    SUM(clicks)                                   AS ads_clicks,
    SUM(impressions)                              AS ads_impressions,
    SUM(conversions)                              AS ads_conversions,
    SUM(conversions_value)                        AS ads_conversions_value,
    SUM(cost_micros) / 1e6                        AS ads_cost_usd
  FROM core.sources.google_ads_search_term_view
  WHERE TO_DATE(__hevo_report_date, 'YYYY/MM/DD') >= DATEADD(MONTH, -4, CURRENT_DATE())
    AND search_term IS NOT NULL
    AND TRIM(search_term) <> ''
  GROUP BY 1,2,3
),
ads_joined AS (
  SELECT
    a.normalized_query,
    a.date,
    a.ad_group_resource_name,
    ag.adgroup,
    c.campaign_name,
    CASE
      WHEN c.campaign_name = 'BW | Search | Creatine' THEN 'ee'
      WHEN c.campaign_name = 'SR | Search | Clinical | Search' THEN 'lc'
      ELSE LOWER(SPLIT_PART(c.campaign_name, ' | ', 2))
    END                                           AS brand_code,
    a.ads_clicks,
    a.ads_impressions,
    a.ads_conversions,
    a.ads_conversions_value,
    a.ads_cost_usd
  FROM ads_raw a
  LEFT JOIN deduped_ad_groups ag
    ON a.ad_group_resource_name = ag.resource_name    -- ag is already QUALIFY rn=1 in its CTE
  LEFT JOIN deduped_campaigns c
    ON ag.campaign_resource_name = c.resource_name    -- c is QUALIFY rn=1
),
ads_agg AS (
  SELECT
    normalized_query,
    date,
    adgroup,
    campaign_name,
    brand_code,
    /* GSC placeholders */
    CAST(NULL AS NUMBER) AS gsc_clicks,
    CAST(NULL AS NUMBER) AS gsc_impressions,
    CAST(NULL AS FLOAT)  AS gsc_ctr,
    CAST(NULL AS VARCHAR) AS gsc_device,
    CAST(NULL AS VARCHAR) AS landing_page,
    /* Sums across any duplicate resource IDs */
    SUM(ads_clicks)            AS ads_clicks,
    SUM(ads_impressions)       AS ads_impressions,
    SUM(ads_conversions)       AS ads_conversions,
    SUM(ads_conversions_value) AS ads_conversions_value,
    SUM(ads_cost_usd)          AS ads_cost_usd,
    /* Recompute rates from sums */
    CASE WHEN SUM(ads_clicks) > 0        THEN SUM(ads_conversions) / NULLIF(SUM(ads_clicks),0) END        AS ads_cvr,
    CASE WHEN SUM(ads_cost_usd) > 0      THEN SUM(ads_conversions_value) / NULLIF(SUM(ads_cost_usd),0) END AS ads_roas,
    CASE WHEN SUM(ads_clicks) > 0        THEN SUM(ads_cost_usd) / NULLIF(SUM(ads_clicks),0) END            AS ads_cpc,
    CASE WHEN SUM(ads_conversions) > 0   THEN SUM(ads_cost_usd) / NULLIF(SUM(ads_conversions),0) END       AS ads_cpa,
    'ads' AS source
  FROM ads_joined
  GROUP BY 1,2,3,4,5
),
-- ------------------------
-- GSC facts (weighted CTR + deterministic device/page)
-- ------------------------
gsc_daily AS (
  SELECT
    LOWER(TRIM(query))                      AS normalized_query,
    TO_DATE(date)                           AS date,
    LOWER(brand_code)                       AS brand_code,
    device,
    page,
    clicks,
    impressions
  FROM core.sandbox.google_search_console
  WHERE query IS NOT NULL
    AND TRIM(query) <> ''
),
gsc_rollup AS (
  SELECT
    normalized_query,
    date,
    brand_code,
    SUM(clicks)                             AS gsc_clicks,
    SUM(impressions)                        AS gsc_impressions,
    /* weighted CTR */
    CASE WHEN SUM(impressions) > 0 THEN SUM(clicks) / NULLIF(SUM(impressions),0) END AS gsc_ctr
  FROM gsc_daily
  GROUP BY 1,2,3
),
gsc_top_device AS (
  SELECT device, normalized_query, date, brand_code
  FROM (
    SELECT
      normalized_query, date, brand_code, device,
      SUM(impressions) AS imp,
      ROW_NUMBER() OVER (PARTITION BY normalized_query, date, brand_code ORDER BY SUM(impressions) DESC) AS rn
    FROM gsc_daily
    GROUP BY 1,2,3,4
  )
  WHERE rn = 1
),
gsc_top_page AS (
  SELECT page AS landing_page, normalized_query, date, brand_code
  FROM (
    SELECT
      normalized_query, date, brand_code, page,
      SUM(impressions) AS imp,
      ROW_NUMBER() OVER (PARTITION BY normalized_query, date, brand_code ORDER BY SUM(impressions) DESC) AS rn
    FROM gsc_daily
    GROUP BY 1,2,3,4
  )
  WHERE rn = 1
),
gsc_agg AS (
  SELECT
    r.normalized_query,
    r.date,
    /* ADS placeholders */
    CAST(NULL AS VARCHAR)                   AS adgroup,
    CAST(NULL AS VARCHAR)                   AS campaign_name,
    r.brand_code,
    r.gsc_clicks,
    r.gsc_impressions,
    r.gsc_ctr,
    td.device                               AS gsc_device,
    tp.landing_page,
    /* ADS placeholders */
    CAST(NULL AS NUMBER)                    AS ads_clicks,
    CAST(NULL AS NUMBER)                    AS ads_impressions,
    CAST(NULL AS NUMBER)                    AS ads_conversions,
    CAST(NULL AS NUMBER)                    AS ads_conversions_value,
    CAST(NULL AS NUMBER)                    AS ads_cost_usd,
    CAST(NULL AS FLOAT)                     AS ads_cvr,
    CAST(NULL AS FLOAT)                     AS ads_roas,
    CAST(NULL AS FLOAT)                     AS ads_cpc,
    CAST(NULL AS FLOAT)                     AS ads_cpa,
    'gsc'                                   AS source
  FROM gsc_rollup r
  LEFT JOIN gsc_top_device td USING (normalized_query, date, brand_code)
  LEFT JOIN gsc_top_page   tp USING (normalized_query, date, brand_code)
),

-- ------------------------
-- Union with explicit column list
-- ------------------------
unioned_data AS (
  SELECT
    normalized_query, date, adgroup, campaign_name, brand_code,
    gsc_clicks, gsc_impressions, gsc_ctr, gsc_device, landing_page,
    ads_clicks, ads_impressions, ads_conversions, ads_conversions_value, ads_cost_usd,
    ads_cvr, ads_roas, ads_cpc, ads_cpa, source
  FROM ads_agg
  UNION ALL
  SELECT
    normalized_query, date, adgroup, campaign_name, brand_code,
    gsc_clicks, gsc_impressions, gsc_ctr, gsc_device, landing_page,
    ads_clicks, ads_impressions, ads_conversions, ads_conversions_value, ads_cost_usd,
    ads_cvr, ads_roas, ads_cpc, ads_cpa, source
  FROM gsc_agg
),

-- ------------------------
-- Rolling baselines from a per-day total (brand+query)
-- ------------------------
ads_daily_totals AS (
  SELECT
    brand_code,
    normalized_query,
    date,
    SUM(ads_clicks)            AS clicks,
    SUM(ads_conversions)       AS convs,
    SUM(ads_conversions_value) AS conv_val,
    SUM(ads_cost_usd)          AS cost
  FROM ads_agg
  GROUP BY 1,2,3
),
ads_daily_rates AS (
  SELECT
    brand_code,
    normalized_query,
    date,
    CASE WHEN clicks > 0 THEN convs / NULLIF(clicks,0) END       AS cvr,
    CASE WHEN cost   > 0 THEN conv_val / NULLIF(cost,0) END      AS roas
  FROM ads_daily_totals
),
baselines AS (
  SELECT
    brand_code,
    normalized_query,
    date,
    AVG(cvr)  OVER (PARTITION BY normalized_query, brand_code
                    ORDER BY date
                    RANGE BETWEEN INTERVAL '29 DAY' PRECEDING AND CURRENT ROW) AS cvr_30d_avg,
    AVG(roas) OVER (PARTITION BY normalized_query, brand_code
                    ORDER BY date
                    RANGE BETWEEN INTERVAL '89 DAY' PRECEDING AND CURRENT ROW) AS roas_90d_avg
  FROM ads_daily_rates
)

-- ------------------------
-- Final projection
-- ------------------------
SELECT
  u.normalized_query,
  u.date,
  u.adgroup,
  u.campaign_name,
  u.brand_code,
  u.gsc_clicks,
  u.gsc_impressions,
  u.gsc_ctr,
  u.gsc_device,
  u.landing_page,
  u.ads_clicks,
  u.ads_impressions,
  u.ads_conversions,
  u.ads_conversions_value,
  u.ads_cost_usd,
  u.ads_cvr,
  u.ads_roas,
  u.ads_cpc,
  u.ads_cpa,
  u.source,
  b.cvr_30d_avg,
  b.roas_90d_avg
FROM unioned_data u
LEFT JOIN baselines b
  ON  u.source = 'ads'
  AND u.normalized_query = b.normalized_query
  AND u.brand_code       = b.brand_code
  AND u.date             = b.date
ORDER BY u.date DESC;