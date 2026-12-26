
import pandas as pd
from pathlib import Path

# Load forecasting results
baseline = pd.read_csv(
    "outputs/baseline_forecast_results.csv"
)

exponential = pd.read_csv(
    "outputs/exponential_smoothing_results.csv"
)

croston_tuned = pd.read_csv(
    "outputs/croston_final_results.csv"
)

# Standardise model names
baseline["model"] = baseline["model"].fillna("Unknown")
exponential["model"] = exponential["model"].fillna("Unknown")

# Combine results
all_results = pd.concat(
    [baseline, exponential, croston_tuned],
    ignore_index=True
)

# Retain comparable metrics
required_columns = [
    "product_category",
    "model",
    "MAE",
    "RMSE",
    "WAPE_pct"
]

all_results = all_results[required_columns]

# Sort by category and MAE
all_results = all_results.sort_values(
    ["product_category", "MAE"]
)

# Count models tested per category
model_counts = (
    all_results
    .groupby("product_category")["model"]
    .nunique()
    .reset_index(name="models_tested")
)

# Select lowest-MAE model per category
best_models = (
    all_results
    .groupby("product_category", as_index=False)
    .first()
    .merge(model_counts, on="product_category")
)

print("\n========== COMPLETE MODEL COMPARISON ==========")
print(all_results.to_string(index=False))

print("\n========== BEST MODEL BY CATEGORY (MAE) ==========")
print(best_models.to_string(index=False))

# Export
Path("outputs").mkdir(exist_ok=True)

all_results.to_csv(
    "outputs/all_model_comparison.csv",
    index=False
)

best_models.to_csv(
    "outputs/best_model_by_category.csv",
    index=False
)

print("\nModel comparison files saved successfully!")
