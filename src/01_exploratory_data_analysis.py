
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
import pandas as pd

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

# 3. Load forecasting dataset
query = """
    SELECT *
    FROM daily_category_forecast
    ORDER BY forecast_date, product_division, product_category;
"""

df = pd.read_sql(query, engine)

# 4. Basic dataset overview
print("\n========== DATASET OVERVIEW ==========")
print("Rows and columns:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head())

print("\nData types:")
print(df.dtypes)

# 5. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())
# 9. Investigate unusually high daily demand
target_category = "Scholar Footwear Retro Legend"

spike_data = df[
    df["product_category"] == target_category
].nlargest(10, "gross_demand")

print("\n========== TOP 10 DEMAND SPIKES ==========")

print(
    spike_data[
        [
            "forecast_date",
            "gross_demand",
            "returned_quantity",
            "products_sold",
            "stores_with_sales"
        ]
    ].to_string(index=False)
)
engine.dispose()


# 6. Convert date column
df["forecast_date"] = pd.to_datetime(df["forecast_date"])

# 7. Category-level demand summary
category_summary = (
    df.groupby(["product_division", "product_category"])
    .agg(
        total_gross_demand=("gross_demand", "sum"),
        total_returns=("returned_quantity", "sum"),
        total_net_demand=("net_quantity", "sum"),
        average_daily_demand=("gross_demand", "mean"),
        maximum_daily_demand=("gross_demand", "max"),
        active_days=("no_recorded_sales", lambda x: (~x).sum()),
        total_days=("forecast_date", "count")
    )
    .reset_index()
)

category_summary["activity_rate_pct"] = (
    category_summary["active_days"]
    / category_summary["total_days"] * 100
)

category_summary = category_summary.sort_values(
    "total_gross_demand", ascending=False
)

print("\n========== CATEGORY-LEVEL DEMAND SUMMARY ==========")
print(category_summary.to_string(index=False))

print("\nTotal gross demand across categories:",
      category_summary["total_gross_demand"].sum())

print("Total returns across categories:",
      category_summary["total_returns"].sum())


import matplotlib.pyplot as plt

# 8. Top 10 categories by gross demand
top_categories = category_summary.head(10).copy()

plt.figure(figsize=(12, 7))

plt.barh(
    top_categories["product_category"],
    top_categories["total_gross_demand"]
)

plt.xlabel("Total Gross Demand (Units)")
plt.ylabel("Product Category")
plt.title("Top 10 Product Categories by Gross Demand")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig("outputs/top_10_category_demand.png", dpi=300)
plt.show()


# 9. Investigate unusually high daily demand
target_category = "Scholar Footwear Retro Legend"

spike_data = df[
    (df["product_category"] == target_category)
].nlargest(10, "gross_demand")

print("\n========== TOP 10 DEMAND SPIKES ==========")
print(
    spike_data[
        [
            "forecast_date",
            "product_division",
            "product_category",
            "gross_demand",
            "returned_quantity",
            "products_sold",
            "stores_with_sales"
        ]
    ].to_string(index=False)
)




# 10. Weekly demand patterns
df["day_of_week"] = df["forecast_date"].dt.day_name()

weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_summary = (
    df.groupby("day_of_week")
    .agg(
        total_demand=("gross_demand", "sum"),
        average_demand=("gross_demand", "mean"),
        category_days=("gross_demand", "count")
    )
    .reindex(weekday_order)
    .reset_index()
)

print("\n========== WEEKLY DEMAND PATTERNS ==========")
print(weekday_summary.to_string(index=False))



# 11. Weekday demand by product category

category_weekday = (
    df.groupby(["product_category", "day_of_week"])
    ["gross_demand"]
    .mean()
    .unstack()
    .reindex(columns=weekday_order)
)

print("\n========== CATEGORY-WISE WEEKDAY DEMAND ==========")
print(category_weekday.round(2).to_string())


# 12. Saturday demand uplift by category

category_weekday["overall_daily_average"] = (
    df.groupby("product_category")["gross_demand"].mean()
)

category_weekday["saturday_uplift_pct"] = (
    (
        category_weekday["Saturday"]
        / category_weekday["overall_daily_average"]
    ) - 1
) * 100

saturday_uplift = (
    category_weekday[
        ["overall_daily_average", "Saturday", "saturday_uplift_pct"]
    ]
    .sort_values("saturday_uplift_pct", ascending=False)
)

print("\n========== SATURDAY DEMAND UPLIFT ==========")
print(saturday_uplift.round(2).to_string())


# 13. Export EDA results

category_summary.to_csv(
    "outputs/category_demand_summary.csv",
    index=False
)

weekday_summary.to_csv(
    "outputs/weekday_demand_summary.csv",
    index=False
)

saturday_uplift.to_csv(
    "outputs/saturday_demand_uplift.csv"
)

print("\nEDA output files saved successfully!")
