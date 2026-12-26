
import pandas as pd
from sqlalchemy import create_engine, URL

# Database connection
# Use your existing PostgreSQL credentials.
# Do not hardcode or commit your password.
url = URL.create(
    drivername="postgresql+psycopg2",
    username="postgres",
    password="@Sayyad786",
    host="localhost",
    port=5432,
    database="retail_demand_db",
)

engine = create_engine(url)

query = """
SELECT
    demand_date,
    store,
    gross_demand
FROM trailblazer_daily_model
ORDER BY store, demand_date;
"""

df = pd.read_sql(query, engine)

df["demand_date"] = pd.to_datetime(df["demand_date"])
df["gross_demand"] = pd.to_numeric(df["gross_demand"])

print("Data loaded successfully")
print("Shape:", df.shape)
print("Stores:", df["store"].nunique())
print("Date range:", df["demand_date"].min(), "to", df["demand_date"].max())

# Chronological split
train = df[df["demand_date"] <= "2026-02-18"].copy()
test = df[df["demand_date"] >= "2026-02-19"].copy()

print("\nTraining shape:", train.shape)
print("Testing shape:", test.shape)


import numpy as np

# Forecasting evaluation
def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = np.mean(np.abs(actual - predicted))

    total_actual = np.sum(np.abs(actual))
    wape = (
        np.sum(np.abs(actual - predicted)) / total_actual * 100
        if total_actual > 0 else np.nan
    )

    bias = np.mean(predicted - actual)

    return mae, wape, bias


# Forecasting methods
def naive_forecast(history, horizon):
    return np.repeat(history[-1], horizon)


def seasonal_naive_forecast(history, horizon, season=7):
    return np.array([
        history[-season + (i % season)]
        for i in range(horizon)
    ])


def moving_average_forecast(history, horizon, window=7):
    return np.repeat(np.mean(history[-window:]), horizon)


def croston_forecast(history, horizon, alpha=0.1):
    history = np.asarray(history, dtype=float)

    nonzero_positions = np.where(history > 0)[0]

    if len(nonzero_positions) == 0:
        return np.zeros(horizon)

    first_position = nonzero_positions[0]
    demand_estimate = history[first_position]
    interval_estimate = first_position + 1
    previous_position = first_position

    for position in nonzero_positions[1:]:
        interval = position - previous_position
        demand_estimate = (
            alpha * history[position]
            + (1 - alpha) * demand_estimate
        )
        interval_estimate = (
            alpha * interval
            + (1 - alpha) * interval_estimate
        )
        previous_position = position

    forecast_value = demand_estimate / interval_estimate
    return np.repeat(forecast_value, horizon)


# Evaluate all four models store by store
results = []

for store in sorted(df["store"].unique()):

    store_train = (
        train[train["store"] == store]
        .sort_values("demand_date")
    )

    store_test = (
        test[test["store"] == store]
        .sort_values("demand_date")
    )

    history = store_train["gross_demand"].to_numpy()
    actual = store_test["gross_demand"].to_numpy()
    horizon = len(actual)

    forecasts = {
        "Naive": naive_forecast(history, horizon),
        "Seasonal Naive": seasonal_naive_forecast(history, horizon),
        "Moving Average 7D": moving_average_forecast(history, horizon),
        "Croston": croston_forecast(history, horizon),
    }

    for model_name, predictions in forecasts.items():

        mae, wape, bias = calculate_metrics(actual, predictions)

        results.append({
            "store": store,
            "model": model_name,
            "MAE": mae,
            "WAPE": wape,
            "Bias": bias
        })


results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/trailblazer_store_forecasting_results.csv",
    index=False
)

print("\nForecast evaluation completed.")
print("Total evaluations:", len(results_df))

print("\nOverall model performance:")
print(
    results_df.groupby("model")[["MAE", "WAPE", "Bias"]]
    .mean()
    .round(3)
    .sort_values("MAE")
)

print("\nBest model by store (MAE):")
best_models = (
    results_df.sort_values(["store", "MAE"])
    .groupby("store")
    .first()
    .reset_index()
)

print(best_models.to_string(index=False))

engine.dispose()