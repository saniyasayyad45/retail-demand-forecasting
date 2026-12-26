
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load train and test datasets
train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")

train_df["forecast_date"] = pd.to_datetime(train_df["forecast_date"])
test_df["forecast_date"] = pd.to_datetime(test_df["forecast_date"])

selected_categories = [
    "Scholar Footwear Trailblazer",
    "Scholar Footwear Retro Legend",
    "Junior Apparel Light Shells"
]

results = []

# 2. Forecast each category
for category in selected_categories:

    train = train_df[
        train_df["product_category"] == category
    ].sort_values("forecast_date")

    test = test_df[
        test_df["product_category"] == category
    ].sort_values("forecast_date")

    # Combine observations in chronological order
    history = train["gross_demand"].tolist()
    actuals = test["gross_demand"].tolist()

    predictions = {
        "Naive": [],
        "Seasonal Naive (7-day)": [],
        "Moving Average (7-day)": []
    }

    # 3. Rolling one-day-ahead forecasts
    for actual in actuals:

        # Naive: most recent observed demand
        predictions["Naive"].append(history[-1])

        # Seasonal naive: demand from the same weekday last week
        predictions["Seasonal Naive (7-day)"].append(history[-7])

        # Moving average: average of the last 7 observed days
        predictions["Moving Average (7-day)"].append(
            np.mean(history[-7:])
        )

        # Reveal actual demand only after making predictions
        history.append(actual)

    # 4. Calculate evaluation metrics
    for model_name, forecast in predictions.items():

        mae = mean_absolute_error(actuals, forecast)

        rmse = np.sqrt(
            mean_squared_error(actuals, forecast)
        )

        total_actual = np.sum(actuals)

        wape = (
            np.sum(np.abs(np.array(actuals) - np.array(forecast)))
            / total_actual * 100
            if total_actual > 0
            else np.nan
        )

        results.append({
            "product_category": category,
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_pct": wape
        })

# 5. Display results
results_df = pd.DataFrame(results)

print("\n========== BASELINE FORECAST RESULTS ==========")
print(
    results_df.sort_values(
        ["product_category", "WAPE_pct"]
    ).to_string(index=False)
)

# 6. Save results
Path("outputs").mkdir(exist_ok=True)

results_df.to_csv(
    "outputs/baseline_forecast_results.csv",
    index=False
)

print("\nBaseline forecast results saved successfully!")
