WITH ads_agg AS (
  SELECT
    LOWER(TRIM(search_term)) AS normalized_query,
    TRY_TO_DATE(__hevo_report_date, 'yyyy/mm/dd') AS date,
    SUM(clicks) AS ads_clicks,
    SUM(impressions) AS ads_impressions,
    SUM(conversions) AS ads_conversions,
    SUM(cost_micros) / 1e6 AS ads_cost_usd
  FROM core.sources.google_ads_search_term_view
  GROUP BY 1, 2
),

gsc_agg AS (
  SELECT
    LOWER(TRIM(query)) AS normalized_query,
    TO_DATE(date) AS date,
    SUM(clicks) AS gsc_clicks,
    SUM(impressions) AS gsc_impressions,
    AVG(ctr) AS gsc_ctr,
    TO_VARCHAR(ARRAY_AGG(DISTINCT device)[0]) AS gsc_device,
    TO_VARCHAR(ARRAY_AGG(DISTINCT page)[0]) AS landing_page
  FROM core.sandbox.google_search_console
  GROUP BY 1, 2
)

SELECT
  g.normalized_query,
  g.date,

  -- GSC Metrics
  g.gsc_clicks,
  g.gsc_impressions,
  g.gsc_ctr,
  g.gsc_device,
  g.landing_page,

  -- Ads Metrics
  a.ads_clicks,
  a.ads_impressions,
  a.ads_conversions,
  a.ads_cost_usd,

  -- Derived Metrics
CASE WHEN NULLIF(a.ads_clicks, 0) IS NOT NULL THEN a.ads_conversions / a.ads_clicks ELSE NULL END AS ads_cvr,
CASE WHEN NULLIF(a.ads_cost_usd, 0) IS NOT NULL THEN a.ads_conversions / a.ads_cost_usd ELSE NULL END AS ads_roas

FROM gsc_agg g
LEFT JOIN ads_agg a
  ON g.normalized_query = a.normalized_query
  AND g.date = a.date
ORDER BY g.date DESC