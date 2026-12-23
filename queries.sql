-- Part B, Task 3: nine named queries for data/care.db (SQLite).
-- Run with: python run_queries.py   (writes outputs/sql_<name>.csv)
-- run_queries.py splits this file on the "-- name:" lines and runs each block as one
-- statement, so every comment sits before its statement, never after it.

-- name: q01_filter
-- Delhi or Pune, charges 600 to 900 inclusive, name starting with A, highest charges first
-- (ties by subscriber_id), rows 6 to 15 of that ordering.
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
-- Per plan with subscribers: count, average charges, churn rate in percent.
-- 100.0 forces decimal division (integer division would give 0).
SELECT p.plan_id,
       COUNT(*) AS subscribers,
       ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
       ROUND(100.0 * SUM(s.churned) / COUNT(*), 2) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s ON s.plan_id = p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
-- Every plan, including the retired one nobody uses. COUNT(s.subscriber_id) skips the NULLs
-- the LEFT JOIN creates, so P08 shows 0 (COUNT(*) would show 1).
SELECT p.plan_id, p.plan_name, COUNT(s.subscriber_id) AS subscribers
FROM plans AS p
LEFT JOIN subscribers AS s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
-- Agents with no ticket: the LEFT JOIN leaves ticket columns NULL for them.
SELECT a.agent_id, a.agent_name
FROM agents AS a
LEFT JOIN tickets AS t ON t.agent_id = a.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
-- Subscribers with a billing ticket and/or a router ticket, counted four ways.
-- Each side is SELECT DISTINCT subscriber_id, so the sets hold one row per subscriber.
SELECT
  (SELECT COUNT(*) FROM (
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
      UNION ALL
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router')) AS n_union_all,
  (SELECT COUNT(*) FROM (
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
      UNION
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router')) AS n_union,
  (SELECT COUNT(*) FROM (
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
      INTERSECT
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router')) AS n_intersect,
  (SELECT COUNT(*) FROM (
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
      EXCEPT
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router')) AS n_billing_only;

-- name: q06_slow_billing_subscribers
-- Two chained CTEs and a single-value subquery: subscribers whose average over their closed
-- billing tickets is above the overall average of closed billing tickets. Top 5.
WITH closed_billing AS (
    SELECT subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
),
per_subscriber AS (
    SELECT subscriber_id,
           COUNT(*) AS n_tickets,
           AVG(resolution_hours) AS avg_hours
    FROM closed_billing
    GROUP BY subscriber_id
)
SELECT subscriber_id, n_tickets, ROUND(avg_hours, 2) AS avg_hours
FROM per_subscriber
WHERE avg_hours > (SELECT AVG(resolution_hours) FROM closed_billing)
ORDER BY avg_hours DESC, subscriber_id
LIMIT 5;

-- name: q07_top_per_city
-- Three highest charges per city. row_num breaks ties by subscriber_id; rnk and dense_rnk
-- rank on charges alone, which is why they differ from row_num when charges tie.
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city
                              ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK()       OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
       ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
-- October and September usage, percentage change and the 3-month moving average ending in
-- October. The windows run over all six months first; the October row is kept afterwards.
-- ROUND(x, 2) on usage_change_pct and usage_3m_avg_gb is required by the brief.
WITH windowed AS (
    SELECT subscriber_id, month, data_gb,
           LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
           AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                              ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg3_gb
    FROM monthly_usage
)
SELECT subscriber_id,
       data_gb AS usage_oct_gb,
       prev_gb AS usage_sep_gb,
       ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct,
       ROUND(avg3_gb, 2) AS usage_3m_avg_gb
FROM windowed
WHERE month = '2026-10'
ORDER BY subscriber_id;

-- name: q09_features
-- Feature table for Part D, one row per subscriber, ordered by subscriber_id.
-- Three CTEs; INNER JOIN to plans and to the October usage row; LEFT JOIN to the two ticket
-- CTEs so that subscribers without such tickets keep NULL (Part D turns the counts into 0).
-- Rounded in SQL: avg_resolution_hours, usage_change_pct, usage_3m_avg_gb.
WITH ticket_stats AS (
    SELECT subscriber_id,
           COUNT(*) AS tickets_90d,
           ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority AS (
    SELECT subscriber_id, COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_oct AS (
    SELECT subscriber_id, usage_change_pct, usage_3m_avg_gb
    FROM (
        SELECT subscriber_id, month,
               ROUND(100.0 * (data_gb - LAG(data_gb) OVER w) / LAG(data_gb) OVER w, 2)
                   AS usage_change_pct,
               ROUND(AVG(data_gb) OVER (w ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2)
                   AS usage_3m_avg_gb
        FROM monthly_usage
        WINDOW w AS (PARTITION BY subscriber_id ORDER BY month)
    )
    WHERE month = '2026-10'
)
SELECT s.subscriber_id,
       p.line,
       s.contract,
       s.tenure_months,
       s.monthly_charges_inr,
       s.support_calls_30d,
       s.autopay,
       t.tickets_90d,
       t.avg_resolution_hours,
       h.high_priority_tickets,
       u.usage_change_pct,
       u.usage_3m_avg_gb,
       s.cancellation_reason,
       s.retention_offer_declined,
       s.churned
FROM subscribers AS s
INNER JOIN plans AS p ON p.plan_id = s.plan_id
INNER JOIN usage_oct AS u ON u.subscriber_id = s.subscriber_id
LEFT JOIN ticket_stats AS t ON t.subscriber_id = s.subscriber_id
LEFT JOIN high_priority AS h ON h.subscriber_id = s.subscriber_id
ORDER BY s.subscriber_id;
