
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# 1. LOAD FINAL TEST PREDICTIONS
# ============================================================

input_file = Path(
    "outputs/trailblazer_final_test_predictions.csv"
)

df = pd.read_csv(input_file)

df["demand_date"] = pd.to_datetime(df["demand_date"])

df["error"] = (
    df["predicted_demand"] - df["actual_demand"]
)

df["absolute_error"] = df["error"].abs()

df["weekday"] = df["demand_date"].dt.day_name()

print("DATA SUMMARY")
print("Rows:", len(df))
print("Stores:", df["store"].nunique())
print(
    "Date range:",
    df["demand_date"].min(),
    "to",
    df["demand_date"].max()
)

# ============================================================
# 2. OVERALL PORTFOLIO PERFORMANCE
# ============================================================

total_actual = df["actual_demand"].abs().sum()

overall_mae = df["absolute_error"].mean()

overall_wape = (
    df["absolute_error"].sum() / total_actual * 100
    if total_actual > 0 else np.nan
)

mean_bias = df["error"].mean()

print("\nOVERALL PERFORMANCE")
print(f"MAE: {overall_mae:.3f}")
print(f"Portfolio WAPE: {overall_wape:.3f}%")
print(f"Mean Bias: {mean_bias:.3f}")

# ============================================================
# 3. STORE-LEVEL ERROR ANALYSIS
# ============================================================

store_analysis = (
    df.groupby("store")
    .agg(
        actual_demand=("actual_demand", "sum"),
        predicted_demand=("predicted_demand", "sum"),
        MAE=("absolute_error", "mean"),
        total_absolute_error=("absolute_error", "sum"),
        mean_bias=("error", "mean"),
        test_days=("demand_date", "count")
    )
    .reset_index()
)

store_analysis["WAPE"] = (
    store_analysis["total_absolute_error"]
    / store_analysis["actual_demand"].abs()
    * 100
).replace([np.inf, -np.inf], np.nan)

store_analysis["total_bias"] = (
    store_analysis["predicted_demand"]
    - store_analysis["actual_demand"]
)

store_analysis = store_analysis.sort_values(
    "WAPE",
    ascending=False
)

print("\nTOP 10 STORES BY WAPE")
print(
    store_analysis[
        ["store", "actual_demand", "predicted_demand",
         "MAE", "WAPE", "mean_bias"]
    ].head(10).round(3).to_string(index=False)
)

# ============================================================
# 4. WEEKDAY-LEVEL ERROR ANALYSIS
# ============================================================

weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

weekday_analysis = (
    df.groupby("weekday")
    .agg(
        actual_demand=("actual_demand", "sum"),
        predicted_demand=("predicted_demand", "sum"),
        MAE=("absolute_error", "mean"),
        total_absolute_error=("absolute_error", "sum"),
        mean_bias=("error", "mean"),
        test_days=("demand_date", "count")
    )
    .reindex(weekday_order)
    .reset_index()
)

weekday_analysis["WAPE"] = (
    weekday_analysis["total_absolute_error"]
    / weekday_analysis["actual_demand"].abs()
    * 100
).replace([np.inf, -np.inf], np.nan)

print("\nWEEKDAY-LEVEL PERFORMANCE")
print(
    weekday_analysis[
        ["weekday", "actual_demand", "predicted_demand",
         "MAE", "WAPE", "mean_bias"]
    ].round(3).to_string(index=False)
)

# ============================================================
# 5. MODEL-LEVEL ERROR ANALYSIS
# ============================================================

model_analysis = (
    df.groupby("selected_model")
    .agg(
        actual_demand=("actual_demand", "sum"),
        predicted_demand=("predicted_demand", "sum"),
        MAE=("absolute_error", "mean"),
        total_absolute_error=("absolute_error", "sum"),
        mean_bias=("error", "mean"),
        store_days=("demand_date", "count")
    )
    .reset_index()
)

model_analysis["WAPE"] = (
    model_analysis["total_absolute_error"]
    / model_analysis["actual_demand"].abs()
    * 100
).replace([np.inf, -np.inf], np.nan)

print("\nMODEL-LEVEL PERFORMANCE")
print(
    model_analysis[
        ["selected_model", "store_days", "MAE",
         "WAPE", "mean_bias"]
    ].round(3).to_string(index=False)
)

# ============================================================
# 6. DAILY PORTFOLIO DEMAND COMPARISON
# ============================================================

daily_analysis = (
    df.groupby("demand_date")
    .agg(
        actual_demand=("actual_demand", "sum"),
        predicted_demand=("predicted_demand", "sum"),
        absolute_error=("absolute_error", "sum")
    )
    .reset_index()
)

daily_analysis["error"] = (
    daily_analysis["predicted_demand"]
    - daily_analysis["actual_demand"]
)

print("\nDAILY PORTFOLIO SUMMARY")
print(
    daily_analysis[
        ["actual_demand", "predicted_demand", "error"]
    ].describe().round(3)
)

# ============================================================
# 7. SAVE ANALYSIS OUTPUTS
# ============================================================

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

store_analysis.to_csv(
    output_dir / "trailblazer_store_error_analysis.csv",
    index=False
)

weekday_analysis.to_csv(
    output_dir / "trailblazer_weekday_error_analysis.csv",
    index=False
)

model_analysis.to_csv(
    output_dir / "trailblazer_model_error_analysis.csv",
    index=False
)

daily_analysis.to_csv(
    output_dir / "trailblazer_daily_portfolio_analysis.csv",
    index=False
)

print("\nANALYSIS FILES SAVED")
print("trailblazer_store_error_analysis.csv")
print("trailblazer_weekday_error_analysis.csv")
print("trailblazer_model_error_analysis.csv")
print("trailblazer_daily_portfolio_analysis.csv")

print("\nForecast error analysis completed.")
