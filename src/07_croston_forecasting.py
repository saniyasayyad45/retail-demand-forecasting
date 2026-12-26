
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load datasets
train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")

train_df["forecast_date"] = pd.to_datetime(train_df["forecast_date"])
test_df["forecast_date"] = pd.to_datetime(test_df["forecast_date"])

selected_categories = [
    "Junior Apparel Light Shells",
    "Junior Apparel Miscellany",
    "Femme Footwear Retro Legend"
]

ALPHA = 0.1

def croston_forecast(history, alpha=0.1):

    values = np.array(history, dtype=float)

    nonzero_positions = np.flatnonzero(values > 0)

    if len(nonzero_positions) == 0:
        return 0.0

    first_position = nonzero_positions[0]

    demand_estimate = values[first_position]
    interval_estimate = first_position + 1

    previous_position = first_position

    for position in nonzero_positions[1:]:

        demand = values[position]
        interval = position - previous_position

        demand_estimate = (
            alpha * demand
            + (1 - alpha) * demand_estimate
        )

        interval_estimate = (
            alpha * interval
            + (1 - alpha) * interval_estimate
        )

        previous_position = position

    if interval_estimate <= 0:
        return 0.0

    return demand_estimate / interval_estimate


results = []

# Evaluate each category
for category in selected_categories:

    train = train_df[
        train_df["product_category"] == category
    ].sort_values("forecast_date")

    test = test_df[
        test_df["product_category"] == category
    ].sort_values("forecast_date")

    history = train["gross_demand"].tolist()
    actuals = test["gross_demand"].tolist()

    forecasts = []

    # Rolling one-day-ahead forecasts
    for actual in actuals:

        forecast = croston_forecast(history, ALPHA)

        forecasts.append(forecast)

        # Add actual demand only after prediction
        history.append(actual)

    # Evaluation metrics
    mae = mean_absolute_error(actuals, forecasts)

    rmse = np.sqrt(
        mean_squared_error(actuals, forecasts)
    )

    total_actual = np.sum(actuals)

    wape = (
        np.sum(np.abs(np.array(actuals) - np.array(forecasts)))
        / total_actual * 100
        if total_actual > 0
        else np.nan
    )

    results.append({
        "product_category": category,
        "model": "Croston",
        "alpha": ALPHA,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape
    })

# Display results
results_df = pd.DataFrame(results)

print("\n========== CROSTON FORECAST RESULTS ==========")
print(results_df.to_string(index=False))

# Export results
Path("outputs").mkdir(exist_ok=True)

results_df.to_csv(
    "outputs/croston_forecast_results.csv",
    index=False
)

print("\nCroston forecast results saved successfully!")
