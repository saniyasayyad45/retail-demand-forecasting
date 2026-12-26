
import pandas as pd
import numpy as np

# 1. Load the forecasting dataset
df = pd.read_csv("data/processed/train_data.csv")

df["forecast_date"] = pd.to_datetime(df["forecast_date"])

# 2. Analyse each category
results = []

for category, group in df.groupby("product_category"):

    demand = group["gross_demand"]

    average_demand = demand.mean()
    std_demand = demand.std()
    zero_days = (demand == 0).sum()
    total_days = len(demand)

    zero_demand_pct = (zero_days / total_days) * 100

    # Coefficient of variation
    cv = (
        std_demand / average_demand
        if average_demand > 0
        else np.nan
    )

    # Average demand interval (ADI)
    nonzero_days = demand[demand > 0]

    adi = (
        total_days / len(nonzero_days)
        if len(nonzero_days) > 0
        else np.nan
    )

    results.append({
        "product_category": category,
        "total_days": total_days,
        "average_daily_demand": average_demand,
        "std_demand": std_demand,
        "zero_demand_days": zero_days,
        "zero_demand_pct": zero_demand_pct,
        "coefficient_of_variation": cv,
        "average_demand_interval": adi
    })

# 3. Create results table
patterns = pd.DataFrame(results)

# 4. Classify demand frequency
def classify_frequency(row):

    if row["average_demand_interval"] >= 1.32:
        return "Intermittent"

    return "Regular"

patterns["demand_frequency"] = patterns.apply(
    classify_frequency, axis=1
)

# 5. Classify demand variability
def classify_variability(row):

    cv_squared = row["coefficient_of_variation"] ** 2

    if cv_squared >= 0.49:
        return "Erratic"

    return "Smooth"

patterns["demand_variability"] = patterns.apply(
    classify_variability, axis=1
)

# 6. Display results
patterns = patterns.sort_values(
    "average_daily_demand",
    ascending=False
)

print("\n========== DEMAND PATTERN ANALYSIS ==========")
print(patterns.to_string(index=False))

print("\n========== FREQUENCY SUMMARY ==========")
print(patterns["demand_frequency"].value_counts())

print("\n========== VARIABILITY SUMMARY ==========")
print(patterns["demand_variability"].value_counts())

# 7. Export results
patterns.to_csv(
    "outputs/demand_pattern_summary.csv",
    index=False
)

print("\nDemand pattern analysis saved successfully!")
