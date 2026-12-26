
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
import pandas as pd
import numpy as np

# 1. Database configuration
DB_USER = "postgres"
DB_PASSWORD = "@Sayyad786"
DB_HOST = "localhost"
DB_PORT = 5432
DB_NAME = "retail_demand_db"

# 2. Connect to PostgreSQL
connection_url = URL.create(
    drivername="postgresql+psycopg2",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME,
)

engine = create_engine(connection_url)

# 3. Load forecasting data
query = """
SELECT *
FROM daily_category_forecast
ORDER BY product_category, forecast_date;
"""

df = pd.read_sql(query, engine)
engine.dispose()

# 4. Prepare dates
df["forecast_date"] = pd.to_datetime(df["forecast_date"])
df = df.sort_values(["product_category", "forecast_date"])

# 5. Create chronological train-test split
train_parts = []
test_parts = []

for category, group in df.groupby("product_category"):

    group = group.sort_values("forecast_date").copy()

    split_index = int(np.ceil(len(group) * 0.80))

    train = group.iloc[:split_index].copy()
    test = group.iloc[split_index:].copy()

    train["dataset"] = "train"
    test["dataset"] = "test"

    train_parts.append(train)
    test_parts.append(test)

train_df = pd.concat(train_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)

# 6. Display split summary
print("\n========== FORECASTING DATA PREPARATION ==========")

print("Total records:", len(df))
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\nCategory-wise split:")

for category in sorted(df["product_category"].unique()):

    train_group = train_df[
        train_df["product_category"] == category
    ]

    test_group = test_df[
        test_df["product_category"] == category
    ]

    print(
        category,
        "| Train:", len(train_group),
        "| Test:", len(test_group),
        "| Train end:", train_group["forecast_date"].max().date(),
        "| Test start:", test_group["forecast_date"].min().date()
    )

# 7. Export datasets
train_df.to_csv("data/processed/train_data.csv", index=False)
test_df.to_csv("data/processed/test_data.csv", index=False)

print("\nTraining and testing datasets saved successfully!")
