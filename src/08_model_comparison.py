
import pandas as pd
from pathlib import Path

baseline = pd.read_csv("outputs/baseline_forecast_results.csv")
exponential = pd.read_csv("outputs/exponential_smoothing_results.csv")
croston_tuned = pd.read_csv("outputs/croston_final_results.csv")

all_results = pd.concat(
    [baseline, exponential, croston_tuned],
    ignore_index=True
)

all_results = all_results[
    ["product_category", "model", "MAE", "RMSE", "WAPE_pct"]
]

all_results = all_results.sort_values(
    ["product_category", "MAE"]
)

model_counts = (
    all_results.groupby("product_category")["model"]
    .nunique()
    .reset_index(name="models_tested")
)

best_models = (
    all_results.groupby("product_category", as_index=False)
    .first()
    .merge(model_counts, on="product_category")
)

print("\n========== COMPLETE MODEL COMPARISON ==========")
print(all_results.to_string(index=False))

print("\n========== BEST MODEL BY CATEGORY (MAE) ==========")
print(best_models.to_string(index=False))

Path("outputs").mkdir(exist_ok=True)

all_results.to_csv("outputs/all_model_comparison.csv", index=False)
best_models.to_csv("outputs/best_model_by_category.csv", index=False)

print("\nModel comparison files saved successfully!")
