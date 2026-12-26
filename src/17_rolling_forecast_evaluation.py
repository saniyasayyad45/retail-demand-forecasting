
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, URL
from pathlib import Path
from getpass import getpass

# ============================================================
# 1. DATABASE CONNECTION
# ============================================================

db_password = getpass("Enter PostgreSQL password: ")

url = URL.create(
    drivername="postgresql+psycopg2",
    username="postgres",
    password=db_password,
    host="localhost",
    port=5432,
    database="retail_demand_db",
)

engine = create_engine(url)

query = """
SELECT demand_date, store, gross_demand
FROM trailblazer_daily_model
ORDER BY store, demand_date;
"""

df = pd.read_sql(query, engine)
engine.dispose()

df["demand_date"] = pd.to_datetime(df["demand_date"])
df["gross_demand"] = pd.to_numeric(df["gross_demand"])

# ============================================================
# 2. DATE SPLITS
# ============================================================

fit_end = pd.Timestamp("2025-12-15")
validation_start = pd.Timestamp("2025-12-16")
validation_end = pd.Timestamp("2026-02-18")
test_start = pd.Timestamp("2026-02-19")

fit_data = df[df["demand_date"] <= fit_end].copy()

validation_data = df[
    (df["demand_date"] >= validation_start)
    & (df["demand_date"] <= validation_end)
].copy()

test_data = df[df["demand_date"] >= test_start].copy()

print("\nDATA SUMMARY")
print("Data loaded:", df.shape)
print("Stores:", df["store"].nunique())
print("Fit rows:", len(fit_data))
print("Validation rows:", len(validation_data))
print("Test rows:", len(test_data))

# ============================================================
# 3. FORECASTING METHODS
# ============================================================

def naive_forecast(history):
    return float(history[-1])


def seasonal_naive_forecast(history, season=7):
    return float(history[-season])


def moving_average_forecast(history, window=7):
    return float(np.mean(history[-window:]))


def croston_forecast(history, alpha=0.1):
    history = np.asarray(history, dtype=float)

    nonzero_positions = np.where(history > 0)[0]

    if len(nonzero_positions) == 0:
        return 0.0

    first = nonzero_positions[0]

    demand_estimate = history[first]
    interval_estimate = first + 1
    previous = first

    for position in nonzero_positions[1:]:

        interval = position - previous

        demand_estimate = (
            alpha * history[position]
            + (1 - alpha) * demand_estimate
        )

        interval_estimate = (
            alpha * interval
            + (1 - alpha) * interval_estimate
        )

        previous = position

    return float(demand_estimate / interval_estimate)


def weekday_average_forecast(history, dates, next_date):

    history_series = pd.Series(
        history,
        index=pd.DatetimeIndex(dates)
    )

    weekday = next_date.day_of_week

    matching_days = history_series[
        history_series.index.day_of_week == weekday
    ]

    if len(matching_days) == 0:
        return float(np.mean(history))

    return float(matching_days.mean())


# ============================================================
# 4. EVALUATION METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual

    mae = np.mean(np.abs(errors))

    total_actual = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(errors)) / total_actual * 100
        if total_actual > 0
        else np.nan
    )

    bias = np.mean(errors)

    return {
        "MAE": mae,
        "WAPE": wape,
        "Bias": bias
    }


# ============================================================
# 5. ROLLING ONE-DAY-AHEAD PREDICTIONS
# ============================================================

def rolling_predictions(
    history_values,
    history_dates,
    evaluation_data,
    model,
    alpha=0.1
):

    history = list(
        np.asarray(history_values, dtype=float)
    )

    dates = list(
        pd.to_datetime(history_dates)
    )

    predictions = []

    for _, row in evaluation_data.iterrows():

        next_date = row["demand_date"]

        if model == "Naive":

            prediction = naive_forecast(history)

        elif model == "Seasonal Naive":

            prediction = seasonal_naive_forecast(history)

        elif model == "Moving Average 7D":

            prediction = moving_average_forecast(history)

        elif model == "Croston":

            prediction = croston_forecast(history, alpha)

        elif model == "Weekday Average":

            prediction = weekday_average_forecast(
                history,
                dates,
                next_date
            )

        else:

            raise ValueError(
                f"Unknown model: {model}"
            )

        prediction = max(0.0, prediction)

        predictions.append(prediction)

        # Actual demand becomes available after prediction.
        history.append(float(row["gross_demand"]))
        dates.append(next_date)

    return np.array(predictions)


# ============================================================
# 6. MODEL SELECTION USING VALIDATION DATA
# ============================================================

models = [
    "Naive",
    "Seasonal Naive",
    "Moving Average 7D",
    "Croston",
    "Weekday Average"
]

alpha_values = [0.05, 0.10, 0.20, 0.30]

validation_results = []
selected_models = {}

for store in sorted(df["store"].unique()):

    store_fit = (
        fit_data[fit_data["store"] == store]
        .sort_values("demand_date")
    )

    store_validation = (
        validation_data[validation_data["store"] == store]
        .sort_values("demand_date")
    )

    history = store_fit["gross_demand"].to_numpy()
    history_dates = store_fit["demand_date"].to_numpy()

    actual = store_validation["gross_demand"].to_numpy()

    best_result = None

    for model in models:

        alphas = (
            alpha_values
            if model == "Croston"
            else [0.1]
        )

        for alpha in alphas:

            predictions = rolling_predictions(
                history,
                history_dates,
                store_validation,
                model,
                alpha
            )

            metrics = calculate_metrics(
                actual,
                predictions
            )

            result = {
                "store": store,
                "model": model,
                "alpha": alpha if model == "Croston" else np.nan,
                **metrics
            }

            validation_results.append(result)

            if (
                best_result is None
                or metrics["MAE"] < best_result["MAE"]
            ):

                best_result = result

    # Store the best model and alpha for this store.
    selected_models[store] = best_result


validation_df = pd.DataFrame(validation_results)


# ============================================================
# 7. FAIR VALIDATION MODEL COMPARISON
# ============================================================

# Croston has four alpha candidates per store.
# Select its best alpha per store before comparing models.

croston_validation = validation_df[
    validation_df["model"] == "Croston"
].copy()

best_croston_per_store = (
    croston_validation
    .sort_values(["store", "MAE"])
    .groupby("store")
    .head(1)
)

other_models_validation = validation_df[
    validation_df["model"] != "Croston"
].copy()

fair_validation_df = pd.concat(
    [
        other_models_validation,
        best_croston_per_store
    ],
    ignore_index=True
)

validation_summary = (
    fair_validation_df
    .groupby("model")[["MAE", "WAPE", "Bias"]]
    .mean()
    .sort_values("MAE")
)


# ============================================================
# 8. FINAL TEST USING SELECTED MODELS
# ============================================================

test_results = []
test_predictions = []

for store in sorted(df["store"].unique()):

    store_train = (
        df[
            (df["store"] == store)
            & (df["demand_date"] <= validation_end)
        ]
        .sort_values("demand_date")
    )

    store_test = (
        test_data[test_data["store"] == store]
        .sort_values("demand_date")
    )

    selection = selected_models[store]

    selected_model = selection["model"]

    selected_alpha = (
        selection["alpha"]
        if selected_model == "Croston"
        else 0.1
    )

    predictions = rolling_predictions(
        store_train["gross_demand"].to_numpy(),
        store_train["demand_date"].to_numpy(),
        store_test,
        selected_model,
        selected_alpha
    )

    actual = store_test["gross_demand"].to_numpy()

    metrics = calculate_metrics(
        actual,
        predictions
    )

    test_results.append({
        "store": store,
        "selected_model": selected_model,
        "selected_alpha": selected_alpha
        if selected_model == "Croston"
        else np.nan,
        **metrics
    })

    # Save daily actual and predicted demand.
    for i, (_, row) in enumerate(store_test.iterrows()):

        test_predictions.append({
            "store": store,
            "demand_date": row["demand_date"],
            "actual_demand": actual[i],
            "predicted_demand": predictions[i],
            "selected_model": selected_model,
            "selected_alpha": selected_alpha
            if selected_model == "Croston"
            else np.nan
        })


test_df = pd.DataFrame(test_results)

predictions_df = pd.DataFrame(test_predictions)


# ============================================================
# 9. OVERALL PORTFOLIO TEST METRICS
# ============================================================

all_actual = predictions_df["actual_demand"].to_numpy()

all_predicted = predictions_df["predicted_demand"].to_numpy()

overall_metrics = calculate_metrics(
    all_actual,
    all_predicted
)

total_bias = np.sum(all_predicted - all_actual)


# ============================================================
# 10. SAVE RESULTS
# ============================================================

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

validation_df.to_csv(
    output_dir / "trailblazer_validation_results.csv",
    index=False
)

fair_validation_df.to_csv(
    output_dir / "trailblazer_fair_validation_comparison.csv",
    index=False
)

test_df.to_csv(
    output_dir / "trailblazer_final_test_results.csv",
    index=False
)

predictions_df.to_csv(
    output_dir / "trailblazer_final_test_predictions.csv",
    index=False
)


# ============================================================
# 11. PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("FAIR VALIDATION MODEL COMPARISON")
print("=" * 60)

print(validation_summary.round(3))


print("\n" + "=" * 60)
print("SELECTED MODELS ACROSS STORES")
print("=" * 60)

print(
    test_df["selected_model"]
    .value_counts()
)


print("\n" + "=" * 60)
print("FINAL TEST: MACRO-AVERAGE STORE PERFORMANCE")
print("=" * 60)

print(
    test_df[["MAE", "WAPE", "Bias"]]
    .mean()
    .round(3)
)


print("\n" + "=" * 60)
print("FINAL TEST: COMBINED PORTFOLIO PERFORMANCE")
print("=" * 60)

print(f"Total store-days evaluated: {len(predictions_df)}")
print(f"Overall MAE: {overall_metrics['MAE']:.3f}")
print(f"Portfolio WAPE: {overall_metrics['WAPE']:.3f}%")
print(f"Mean daily bias: {overall_metrics['Bias']:.3f}")
print(f"Total bias across store-days: {total_bias:.3f}")


print("\n" + "=" * 60)
print("STORE-LEVEL FINAL TEST RESULTS")
print("=" * 60)

print(
    test_df.round(3).to_string(index=False)
)


print("\n" + "=" * 60)
print("OUTPUT FILES SAVED")
print("=" * 60)

print("outputs/trailblazer_validation_results.csv")
print("outputs/trailblazer_fair_validation_comparison.csv")
print("outputs/trailblazer_final_test_results.csv")
print("outputs/trailblazer_final_test_predictions.csv")

print("\nForecast evaluation completed successfully.")
