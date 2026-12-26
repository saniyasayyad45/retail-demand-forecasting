
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "inventory"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load database credentials from project root .env
load_dotenv(PROJECT_ROOT / ".env")

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

required_values = {
    "DB_USER": DB_USER,
    "DB_PASSWORD": DB_PASSWORD,
    "DB_HOST": DB_HOST,
    "DB_PORT": DB_PORT,
    "DB_NAME": DB_NAME
}

missing_values = [
    key for key, value in required_values.items()
    if not value
]

if missing_values:
    raise ValueError(
        f"Missing database variables in .env: {missing_values}"
    )


# ==================================================
# 2. DATABASE CONNECTION
# ==================================================

connection_url = URL.create(
    drivername="postgresql+psycopg2",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=int(DB_PORT),
    database=DB_NAME
)

engine = create_engine(connection_url)


# ==================================================
# 3. STORE-SKU INVENTORY DATASET QUERY
# ==================================================

query = text("""
WITH parameters AS (
    SELECT
        DATE '2026-04-24' AS snapshot_date,
        DATE '2026-03-28' AS demand_start_date,
        DATE '2026-04-24' AS demand_end_date
),

-- Recent demand for each store and product
recent_demand AS (
    SELECT
        s.store,
        s.product_no,

        MAX(s.product_description) AS product_description,
        MAX(s.product_division) AS product_division,
        MAX(s.product_category) AS product_category,

        SUM(s.gross_demand) AS gross_demand_28d,
        SUM(s.returned_quantity) AS returned_quantity_28d,

        COUNT(DISTINCT s.transaction_date)
            AS selling_days_28d

    FROM clean_sales s
    CROSS JOIN parameters p

    WHERE s.transaction_date BETWEEN
          p.demand_start_date AND p.demand_end_date

      AND s.product_category =
          'Scholar Footwear Trailblazer'

    GROUP BY
        s.store,
        s.product_no
),

-- Inventory valid on the selected snapshot date
inventory_snapshot AS (
    SELECT
        i.store,
        i.product_no,

        MAX(i.product_description) AS product_description,
        MAX(i.product_division) AS product_division,
        MAX(i.product_category) AS product_category,

        SUM(i.qty_on_hand) AS current_stock,
        SUM(i.cost_of_stocks) AS inventory_value,

        COUNT(*) AS inventory_record_count,

        BOOL_OR(i.has_valid_positive_unit_cost)
            AS has_valid_positive_unit_cost,

        BOOL_OR(i.has_negative_stock)
            AS has_negative_stock

    FROM clean_inventory i
    CROSS JOIN parameters p

    WHERE i.start_date <= p.snapshot_date
      AND i.end_date >= p.snapshot_date

      AND i.product_category =
          'Scholar Footwear Trailblazer'

    GROUP BY
        i.store,
        i.product_no
),

-- Include products found in either demand or inventory
all_combinations AS (
    SELECT store, product_no
    FROM recent_demand

    UNION

    SELECT store, product_no
    FROM inventory_snapshot
)

SELECT
    c.store,
    c.product_no,

    COALESCE(
        d.product_description,
        i.product_description
    ) AS product_description,

    COALESCE(
        d.product_division,
        i.product_division
    ) AS product_division,

    COALESCE(
        d.product_category,
        i.product_category
    ) AS product_category,

    COALESCE(d.gross_demand_28d, 0)
        AS gross_demand_28d,

    COALESCE(d.returned_quantity_28d, 0)
        AS returned_quantity_28d,

    COALESCE(d.selling_days_28d, 0)
        AS selling_days_28d,

    i.current_stock,
    i.inventory_value,

    COALESCE(i.inventory_record_count, 0)
        AS inventory_record_count,

    (i.inventory_record_count IS NOT NULL)
        AS has_inventory_record,

    COALESCE(
        i.has_valid_positive_unit_cost,
        FALSE
    ) AS has_valid_positive_unit_cost,

    COALESCE(
        i.has_negative_stock,
        FALSE
    ) AS has_negative_stock,

    CASE
        WHEN i.inventory_record_count IS NULL
            THEN 'Unknown Inventory'

        WHEN i.current_stock < 0
            THEN 'Negative Stock'

        WHEN i.current_stock = 0
            THEN 'Zero Stock'

        WHEN i.current_stock > 0
            THEN 'Positive Stock'

        ELSE 'Other'
    END AS inventory_status

FROM all_combinations c

LEFT JOIN recent_demand d
    ON c.store = d.store
   AND c.product_no = d.product_no

LEFT JOIN inventory_snapshot i
    ON c.store = i.store
   AND c.product_no = i.product_no

ORDER BY
    c.store,
    c.product_no;
""")


# ==================================================
# 4. EXECUTE QUERY AND EXPORT DATASET
# ==================================================

try:
    print("=" * 55)
    print("BUILDING STORE-SKU INVENTORY DATASET")
    print("=" * 55)

    with engine.connect() as connection:
        df = pd.read_sql(query, connection)

    print("\nDataset loaded successfully!")

    # Save CSV
    output_file = (
        OUTPUT_DIR /
        "trailblazer_store_sku_inventory.csv"
    )

    df.to_csv(output_file, index=False)

    # ==================================================
    # 5. DATASET VALIDATION SUMMARY
    # ==================================================

    print("\nDATASET SUMMARY")
    print("-" * 55)

    print("Total rows:", len(df))
    print("Unique stores:", df["store"].nunique())
    print("Unique products:", df["product_no"].nunique())

    print("\nInventory status:")
    print(
        df["inventory_status"]
        .value_counts(dropna=False)
    )

    print("\nDemand summary:")
    print(
        df["gross_demand_28d"]
        .describe()
        .round(2)
    )

    print("\nInventory record availability:")
    print(
        df["has_inventory_record"]
        .value_counts()
    )

    print("\nFirst 10 records:")
    print(
        df.head(10).to_string(index=False)
    )

    print("\nCSV saved successfully:")
    print(output_file)

    print("\n" + "=" * 55)
    print("DATASET BUILD COMPLETED")
    print("=" * 55)

finally:
    engine.dispose()
