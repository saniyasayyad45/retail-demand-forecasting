
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
import pandas as pd

DB_USER = "postgres"
DB_PASSWORD = "@Sayyad786"
DB_HOST = "localhost"
DB_PORT = 5432
DB_NAME = "retail_demand_db"

connection_url = URL.create(
    drivername="postgresql+psycopg2",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME,
)

engine = create_engine(connection_url)

try:
    query = text("""
        SELECT *
        FROM daily_category_forecast
        ORDER BY forecast_date, product_division, product_category;
    """)

    df = pd.read_sql(query, engine)

    print("Data loaded successfully!")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDataset shape:", df.shape)
    print("\nDate range:")
    print(df["forecast_date"].min(), "to", df["forecast_date"].max())
    print("\nNumber of categories:",
          df[["product_division", "product_category"]]
          .drop_duplicates().shape[0])

finally:
    engine.dispose()
