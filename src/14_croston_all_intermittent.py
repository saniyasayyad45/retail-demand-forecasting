
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load datasets
train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")

train_df["forecast_date"] = pd.to_datetime(train_df["forecast_date"])
test_df["forecast_date"] = pd.to_datetime(test_df["forecast_date"])

# Eight intermittent categories from demand_pattern_summary.csv
intermittent_categories = [
    "Femme Footwear Boot Collection",
    "Femme Footwear Retro Legend",
    "Junior Apparel Trousers",
    "Junior Apparel Denim Classics",
    "Femme Footwear Modern Legend",
    "Junior Apparel Outer Shells",
    "Junior Apparel Miscellany",
    "Junior Apparel Light Shells"
]

alpha_values = [0.05, 0.10, 0.20, 0.30]


def croston_forecast(history, alpha):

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

    return (
        demand_estimate / interval_estimate
        if interval_estimate > 0
        else 0.0
    )


# ---------------------------------------
# PART 1: ALPHA TUNING ON TRAINING DATA
# ---------------------------------------

tuning_results = []

for category in intermittent_categories:

    category_df = train_df[
        train_df["product_category"] == category
    ].sort_values("forecast_date")

    demand = category_df["gross_demand"].tolist()

    split_index = int(len(demand) * 0.80)

    history = demand[:split_index]
    validation = demand[split_index:]

    for alpha in alpha_values:

        rolling_history = history.copy()
        forecasts = []

        for actual in validation:

            forecast = croston_forecast(
                rolling_history,
                alpha
            )

            forecasts.append(forecast)
            rolling_history.append(actual)

        mae = mean_absolute_error(validation, forecasts)

        rmse = np.sqrt(
            mean_squared_error(validation, forecasts)
        )

        total_actual = np.sum(validation)

        wape = (
            np.sum(
                np.abs(
                    np.array(validation) - np.array(forecasts)
                )
            ) / total_actual * 100
            if total_actual > 0
            else np.nan
        )

        tuning_results.append({
            "product_category": category,
            "alpha": alpha,
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_pct": wape
        })


tuning_df = pd.DataFrame(tuning_results)

best_alpha = (
    tuning_df.sort_values("MAE")
    .groupby("product_category")
    .first()
    .reset_index()
)

# ---------------------------------------
# PART 2: FINAL TEST EVALUATION
# ---------------------------------------

test_results = []
prediction_records = []

for _, row in best_alpha.iterrows():

    category = row["product_category"]
    alpha = float(row["alpha"])

    train_category = train_df[
        train_df["product_category"] == category
    ].sort_values("forecast_date")

    test_category = test_df[
        test_df["product_category"] == category
    ].sort_values("forecast_date")

    history = train_category["gross_demand"].tolist()
    actuals = test_category["gross_demand"].tolist()

    forecasts = []

    for actual in actuals:

        forecast = croston_forecast(history, alpha)

        forecasts.append(forecast)
        history.append(actual)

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

    test_results.append({
        "product_category": category,
        "model": "Croston (Tuned)",
        "alpha": alpha,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape,
        "test_days": len(actuals)
    })

    for date, actual, forecast in zip(
        test_category["forecast_date"],
        actuals,
        forecasts
    ):
        prediction_records.append({
            "forecast_date": date,
            "product_category": category,
            "actual_demand": actual,
            "forecast_demand": forecast,
            "alpha": alpha
        })


# ---------------------------------------
# PART 3: DISPLAY AND EXPORT
# ---------------------------------------

test_results_df = pd.DataFrame(test_results)
predictions_df = pd.DataFrame(prediction_records)

print("\n========== CROSTON ALPHA TUNING ==========")
print(tuning_df.to_string(index=False))

print("\n========== SELECTED ALPHA BY CATEGORY ==========")
print(best_alpha.to_string(index=False))

print("\n========== CROSTON FINAL TEST RESULTS ==========")
print(test_results_df.to_string(index=False))

Path("outputs").mkdir(exist_ok=True)

tuning_df.to_csv(
    "outputs/croston_all_intermittent_tuning.csv",
    index=False
)

best_alpha.to_csv(
    "outputs/croston_all_intermittent_best_alpha.csv",
    index=False
)

test_results_df.to_csv(
    "outputs/croston_all_intermittent_results.csv",
    index=False
)

predictions_df.to_csv(
    "outputs/croston_all_intermittent_predictions.csv",
    index=False
)

print("\nAll Croston experiment files saved successfully!")
