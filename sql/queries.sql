-- Analytical queries on the sales + calendar tables (SQLite).
-- Each block starts with "-- name: <id>" so Python can run it by name.

-- name: monthly_sales_by_store
-- JOIN + GROUP BY: total sales per store per month.
SELECT c.year, c.month, s.store, SUM(s.sales) AS total_sales
FROM sales AS s
JOIN calendar AS c ON s.date = c.date
GROUP BY c.year, c.month, s.store
ORDER BY c.year, c.month, s.store;

-- name: top_items
-- GROUP BY + ORDER BY + LIMIT: the 10 best selling items.
SELECT item,
       SUM(sales)             AS total_sales,
       ROUND(AVG(sales), 2)   AS avg_daily_sales
FROM sales
GROUP BY item
ORDER BY total_sales DESC
LIMIT 10;

-- name: weekday_pattern
-- JOIN + GROUP BY: average sales per day of week (0 = Monday).
SELECT c.dow, c.dow_name, ROUND(AVG(s.sales), 2) AS avg_sales
FROM sales AS s
JOIN calendar AS c ON s.date = c.date
GROUP BY c.dow, c.dow_name
ORDER BY c.dow;

-- name: running_total_by_store
-- WINDOW FUNCTION: cumulative sales per store over time.
WITH monthly AS (
    SELECT s.store, c.year, c.month, SUM(s.sales) AS monthly_sales
    FROM sales AS s
    JOIN calendar AS c ON s.date = c.date
    GROUP BY s.store, c.year, c.month
)
SELECT store, year, month, monthly_sales,
       SUM(monthly_sales) OVER (PARTITION BY store ORDER BY year, month) AS running_total
FROM monthly
ORDER BY store, year, month;

-- name: store_rank_per_year
-- WINDOW FUNCTION: rank stores by sales inside each year.
WITH yearly AS (
    SELECT c.year, s.store, SUM(s.sales) AS total_sales
    FROM sales AS s
    JOIN calendar AS c ON s.date = c.date
    GROUP BY c.year, s.store
)
SELECT year, store, total_sales,
       RANK() OVER (PARTITION BY year ORDER BY total_sales DESC) AS sales_rank
FROM yearly
ORDER BY year, sales_rank;

-- name: yoy_growth_by_month
-- WINDOW FUNCTION (LAG): month total vs the same month a year earlier.
WITH monthly AS (
    SELECT c.year, c.month, SUM(s.sales) AS total_sales
    FROM sales AS s
    JOIN calendar AS c ON s.date = c.date
    GROUP BY c.year, c.month
)
SELECT year, month, total_sales,
       LAG(total_sales, 12) OVER (ORDER BY year, month) AS same_month_last_year,
       ROUND(100.0 * (total_sales - LAG(total_sales, 12) OVER (ORDER BY year, month))
             / LAG(total_sales, 12) OVER (ORDER BY year, month), 1) AS yoy_pct
FROM monthly
ORDER BY year, month;
