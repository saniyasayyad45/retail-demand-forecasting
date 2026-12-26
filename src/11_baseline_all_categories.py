
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load train and test datasets
train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")

train_df["forecast_date"] = pd.to_datetime(train_df["forecast_date"])
test_df["forecast_date"] = pd.to_datetime(test_df["forecast_date"])

# Automatically select all categories
selected_categories = sorted(
    train_df["product_category"].dropna().unique()
)

results = []

for category in selected_categories:

    train = train_df[
        train_df["product_category"] == category
    ].sort_values("forecast_date")

    test = test_df[
        test_df["product_category"] == category
    ].sort_values("forecast_date")

    history = train["gross_demand"].tolist()
    actuals = test["gross_demand"].tolist()

    predictions = {
        "Naive": [],
        "Seasonal Naive (7-day)": [],
        "Moving Average (7-day)": []
    }

    # Rolling one-day-ahead evaluation
    for actual in actuals:

        predictions["Naive"].append(history[-1])

        predictions["Seasonal Naive (7-day)"].append(
            history[-7]
        )

        predictions["Moving Average (7-day)"].append(
            np.mean(history[-7:])
        )

        history.append(actual)

    # Calculate metrics
    for model_name, forecast in predictions.items():

        mae = mean_absolute_error(actuals, forecast)

        rmse = np.sqrt(
            mean_squared_error(actuals, forecast)
        )

        total_actual = np.sum(actuals)

        wape = (
            np.sum(
                np.abs(
                    np.array(actuals) - np.array(forecast)
                )
            ) / total_actual * 100
            if total_actual > 0
            else np.nan
        )

        results.append({
            "product_category": category,
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_pct": wape,
            "test_days": len(actuals)
        })

# Display results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["product_category", "MAE"]
)

print("\n========== BASELINE RESULTS: ALL CATEGORIES ==========")
print(results_df.to_string(index=False))

# Save results separately
Path("outputs").mkdir(exist_ok=True)

results_df.to_csv(
    "outputs/baseline_all_categories.csv",
    index=False
)

print("\nTotal categories evaluated:", len(selected_categories))
print("Total model evaluations:", len(results_df))
print("Results saved to outputs/baseline_all_categories.csv")
