
from pathlib import Path

import pandas as pd
import numpy as np


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "inventory"
    / "trailblazer_store_sku_inventory.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "inventory"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD DATA
# ==================================================

print("=" * 55)
print("REPLENISHMENT SCENARIO ANALYSIS")
print("=" * 55)

df = pd.read_csv(INPUT_FILE)

print("\nInput rows:", len(df))


# ==================================================
# 3. CALCULATE AVERAGE DAILY DEMAND
# ==================================================

OBSERVATION_DAYS = 28

df["avg_daily_demand"] = (
    df["gross_demand_28d"] / OBSERVATION_DAYS
)


# ==================================================
# 4. DEFINE INVENTORY ELIGIBILITY
# ==================================================

# Only known, non-negative inventory is eligible
# for automatic replenishment calculations.

df["replenishment_eligible"] = (
    df["has_inventory_record"]
    & df["current_stock"].notna()
    & (df["current_stock"] >= 0)
)


# ==================================================
# 5. CALCULATE COVERAGE SCENARIOS
# ==================================================

coverage_days_list = [7, 14, 28]

scenario_results = []

for coverage_days in coverage_days_list:

    scenario = df.copy()

    scenario["coverage_days"] = coverage_days

    # Target stock based on recent average demand
    scenario["target_stock"] = np.ceil(
        scenario["avg_daily_demand"] * coverage_days
    )

    # Calculate replenishment only for eligible records
    scenario["suggested_replenishment"] = np.where(
        scenario["replenishment_eligible"],

        np.maximum(
            0,
            scenario["target_stock"]
            - scenario["current_stock"]
        ),

        np.nan
    )

    # Decision classification
    scenario["decision_status"] = np.select(

        [
            ~scenario["has_inventory_record"],

            scenario["current_stock"].notna()
            & (scenario["current_stock"] < 0),

            scenario["replenishment_eligible"]
            & (scenario["suggested_replenishment"] > 0),

            scenario["replenishment_eligible"]
            & (scenario["suggested_replenishment"] == 0)
        ],

        [
            "Unknown Inventory",
            "Investigate Negative Stock",
            "Replenishment Suggested",
            "Stock Sufficient for Scenario"
        ],

        default="Review Required"
    )

    scenario_results.append(scenario)


# ==================================================
# 6. COMBINE ALL SCENARIOS
# ==================================================

final_df = pd.concat(
    scenario_results,
    ignore_index=True
)


# ==================================================
# 7. SAVE DETAILED RESULTS
# ==================================================

detail_file = (
    OUTPUT_DIR / "trailblazer_replenishment_scenarios.csv"
)

final_df.to_csv(detail_file, index=False)


# ==================================================
# 8. CREATE SCENARIO SUMMARY
# ==================================================

summary = (
    final_df
    .groupby("coverage_days")
    .agg(
        total_combinations=("product_no", "size"),

        eligible_combinations=(
            "replenishment_eligible",
            "sum"
        ),

        replenishment_cases=(
            "decision_status",
            lambda x: (x == "Replenishment Suggested").sum()
        ),

        sufficient_cases=(
            "decision_status",
            lambda x: (
                x == "Stock Sufficient for Scenario"
            ).sum()
        ),

        unknown_inventory_cases=(
            "decision_status",
            lambda x: (x == "Unknown Inventory").sum()
        ),

        negative_stock_cases=(
            "decision_status",
            lambda x: (
                x == "Investigate Negative Stock"
            ).sum()
        ),

        suggested_units=(
            "suggested_replenishment",
            "sum"
        )
    )
    .reset_index()
)

summary["suggested_units"] = (
    summary["suggested_units"].round(0)
)

summary_file = (
    OUTPUT_DIR / "trailblazer_replenishment_summary.csv"
)

summary.to_csv(summary_file, index=False)


# ==================================================
# 9. DISPLAY RESULTS
# ==================================================

print("\nSCENARIO SUMMARY")
print("-" * 55)

print(summary.to_string(index=False))


print("\nDECISION STATUS BREAKDOWN")
print("-" * 55)

for coverage_days in coverage_days_list:

    print(f"\nCoverage: {coverage_days} days")

    subset = final_df[
        final_df["coverage_days"] == coverage_days
    ]

    print(
        subset["decision_status"]
        .value_counts()
    )


# ==================================================
# 10. DISPLAY TOP REPLENISHMENT REQUIREMENTS
# ==================================================

print("\nTOP 15 REPLENISHMENT REQUIREMENTS (28 DAYS)")
print("-" * 55)

top_replenishment = (
    final_df[
        (final_df["coverage_days"] == 28)
        & (final_df["decision_status"]
           == "Replenishment Suggested")
    ]
    .sort_values(
        "suggested_replenishment",
        ascending=False
    )
    [[
        "store",
        "product_no",
        "gross_demand_28d",
        "current_stock",
        "target_stock",
        "suggested_replenishment"
    ]]
    .head(15)
)

print(top_replenishment.to_string(index=False))


print("\n" + "=" * 55)
print("REPLENISHMENT ANALYSIS COMPLETED")
print("=" * 55)

print("\nFiles saved:")
print(detail_file)
print(summary_file)
