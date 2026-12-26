
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load training data
df = pd.read_csv("data/processed/train_data.csv")
df["forecast_date"] = pd.to_datetime(df["forecast_date"])

# Select three contrasting categories
selected_categories = [
    "Scholar Footwear Trailblazer",
    "Scholar Footwear Retro Legend",
    "Junior Apparel Light Shells"
]

# Create output folder
Path("outputs").mkdir(exist_ok=True)

# Plot each category
fig, axes = plt.subplots(
    nrows=3,
    ncols=1,
    figsize=(14, 12)
)

for ax, category in zip(axes, selected_categories):

    category_data = df[
        df["product_category"] == category
    ].sort_values("forecast_date")

    ax.plot(
        category_data["forecast_date"],
        category_data["gross_demand"],
        linewidth=1.2
    )

    ax.set_title(category)
    ax.set_ylabel("Daily demand (units)")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Date")

fig.suptitle(
    "Daily Demand Patterns Across Three Retail Categories",
    fontsize=15
)

plt.tight_layout()

# Save chart instead of opening a separate window
plt.savefig(
    "outputs/demand_pattern_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Demand visualization saved successfully!")
