
import pandas as pd
from pathlib import Path

# Load expanded model results
baseline = pd.read_csv(
    "outputs/baseline_all_categories.csv"
)

exponential = pd.read_csv(
    "outputs/exponential_smoothing_all_categories.csv"
)

croston = pd.read_csv(
    "outputs/croston_final_results.csv"
)

# Combine all results
all_results = pd.concat(
    [baseline, exponential, croston],
    ignore_index=True
)

# Standardise model result columns
all_results = all_results[
    [
        "product_category",
        "model",
        "MAE",
        "RMSE",
        "WAPE_pct"
    ]
]

# Sort by category and MAE
all_results = all_results.sort_values(
    ["product_category", "MAE"]
)

# Count models tested per category
model_counts = (
    all_results.groupby("product_category")["model"]
    .nunique()
    .reset_index(name="models_tested")
)

# Identify lowest-MAE model for each category
best_models = (
    all_results.groupby("product_category", as_index=False)
    .first()
    .merge(model_counts, on="product_category")
)

print("\n========== EXPANDED MODEL COMPARISON ==========")
print(all_results.to_string(index=False))

print("\n========== BEST MODEL BY CATEGORY ==========")
print(best_models.to_string(index=False))

# Save results
Path("outputs").mkdir(exist_ok=True)

all_results.to_csv(
    "outputs/expanded_model_comparison.csv",
    index=False
)

best_models.to_csv(
    "outputs/expanded_best_model_by_category.csv",
    index=False
)

print("\nCategories evaluated:", all_results["product_category"].nunique())
print("Total model evaluations:", len(all_results))
print("Comparison files saved successfully!")
