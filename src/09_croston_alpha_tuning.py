
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load training data only
df = pd.read_csv("data/processed/train_data.csv")
df["forecast_date"] = pd.to_datetime(df["forecast_date"])

selected_categories = [
    "Junior Apparel Light Shells",
    "Junior Apparel Miscellany",
    "Femme Footwear Retro Legend"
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


results = []

for category in selected_categories:

    category_df = df[
        df["product_category"] == category
    ].sort_values("forecast_date")

    demand = category_df["gross_demand"].tolist()

    # Chronological 80/20 validation split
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

        results.append({
            "product_category": category,
            "alpha": alpha,
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_pct": wape
        })


results_df = pd.DataFrame(results)

print("\n========== CROSTON ALPHA TUNING ==========")
print(
    results_df.sort_values(
        ["product_category", "MAE"]
    ).to_string(index=False)
)

# Select alpha using validation MAE
best_alpha = (
    results_df
    .sort_values("MAE")
    .groupby("product_category")
    .first()
    .reset_index()
)

print("\n========== BEST ALPHA BY CATEGORY ==========")
print(best_alpha.to_string(index=False))

Path("outputs").mkdir(exist_ok=True)

results_df.to_csv(
    "outputs/croston_alpha_tuning.csv",
    index=False
)

best_alpha.to_csv(
    "outputs/croston_best_alpha.csv",
    index=False
)

print("\nCroston alpha tuning completed successfully!")
