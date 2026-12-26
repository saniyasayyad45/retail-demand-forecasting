
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

# Load datasets
train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")

train_df["forecast_date"] = pd.to_datetime(train_df["forecast_date"])
test_df["forecast_date"] = pd.to_datetime(test_df["forecast_date"])

# Select all categories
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

    forecasts = []

    # Rolling one-day-ahead evaluation
    for actual in actuals:

        model = SimpleExpSmoothing(
            history,
            initialization_method="estimated"
        )

        fitted_model = model.fit(optimized=True)

        forecast = float(fitted_model.forecast(1)[0])

        # Demand cannot be negative
        forecast = max(0, forecast)

        forecasts.append(forecast)

        # Add actual only after forecasting
        history.append(actual)

    # Calculate evaluation metrics
    mae = mean_absolute_error(actuals, forecasts)

    rmse = np.sqrt(
        mean_squared_error(actuals, forecasts)
    )

    total_actual = np.sum(actuals)

    wape = (
        np.sum(
            np.abs(
                np.array(actuals) - np.array(forecasts)
            )
        ) / total_actual * 100
        if total_actual > 0
        else np.nan
    )

    results.append({
        "product_category": category,
        "model": "Simple Exponential Smoothing",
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

print("\n========== SES RESULTS: ALL CATEGORIES ==========")
print(results_df.to_string(index=False))

# Save separately
Path("outputs").mkdir(exist_ok=True)

results_df.to_csv(
    "outputs/exponential_smoothing_all_categories.csv",
    index=False
)

print("\nTotal categories evaluated:", len(selected_categories))
print("Results saved to outputs/exponential_smoothing_all_categories.csv")
