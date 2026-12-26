
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

# 1. Load datasets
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

# 2. Evaluate each category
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

    # 3. Rolling one-day-ahead evaluation
    for actual in actuals:

        model = SimpleExpSmoothing(
            history,
            initialization_method="estimated"
        )

        fitted_model = model.fit(optimized=True)

        forecast = fitted_model.forecast(1)[0]

        # Demand cannot be negative
        forecast = max(0, forecast)

        forecasts.append(forecast)

        # Add actual observation after forecasting
        history.append(actual)

    # 4. Calculate metrics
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
        "model": "Simple Exponential Smoothing",
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape
    })

# 5. Display results
results_df = pd.DataFrame(results)

print("\n========== EXPONENTIAL SMOOTHING RESULTS ==========")
print(results_df.to_string(index=False))

# 6. Save results
Path("outputs").mkdir(exist_ok=True)

results_df.to_csv(
    "outputs/exponential_smoothing_results.csv",
    index=False
)

print("\nExponential smoothing results saved successfully!")
