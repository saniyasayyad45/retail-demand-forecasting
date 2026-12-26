# 📦 Retail Demand Forecasting & Inventory Optimization

### Analysing 125K+ retail transactions to understand demand patterns, evaluate forecasting methods, and identify inventory replenishment and redistribution opportunities across 40 stores.

An end-to-end retail analytics project using Python and PostgreSQL to investigate sales trends, forecast store-level demand, analyse inventory availability, and develop data-driven replenishment and redistribution scenarios.

The project combines exploratory data analysis, SQL-based data processing, statistical forecasting, model evaluation, and inventory analytics to translate historical retail data into actionable business insights.

## 📊 Project at a Glance

| Project Area | Work Completed | Key Result |
|---|---|---:|
| Retail Data Analysis | Sales and inventory analysis | 125,751 sales records |
| Inventory Data Analysis | Inventory cleaning and validation | 284,755 inventory records |
| Store-Level Analysis | Trailblazer store-product analysis | 3,815 combinations |
| Demand Forecasting | Forecasting across individual stores | 40 stores |
| Forecast Evaluation | Statistical model comparison | 73.446% portfolio WAPE |
| Replenishment Planning | 7-, 14-, and 28-day coverage scenarios | 414 suggested units at 28 days |
| Stock Redistribution | Donor-receiver allocation | 174 potential transfer units |

**Technologies:** Python · PostgreSQL · Pandas · NumPy · Matplotlib · Scikit-learn

---

## 🎯 1. Business Problem

Retailers need to balance product availability with inventory investment.

Insufficient stock can result in missed sales opportunities, while excess inventory can tie up working capital and create inefficient stock distribution across stores.

This project investigates five business questions:

1. How does product demand vary across stores and time?
2. Which forecasting methods best capture store-level demand patterns?
3. Which store-product combinations may require replenishment?
4. Where does inventory remain available despite low recorded demand?
5. Can existing inventory be redistributed to stores with demand and zero recorded stock?

**Business objective:** Use historical sales and inventory data to support better demand planning, replenishment decisions, and inventory allocation.

---

## 📁 2. Dataset & Data Preparation

**Dataset:** [Retail Transactions and Stocks Data – Mendeley Data](https://data.mendeley.com/datasets/27x8mjm8k4/1)

Two datasets were used:

- `retail_sales_ml_apl.csv`
- `retail_inventory_ml_apl.csv`

### Dataset overview

| Attribute | Value |
|---|---:|
| Stores | 40 |
| Products | 2,326 |
| Sales records | 125,751 |
| Inventory records | 284,755 |
| Sales period | June 2025 – April 2026 |

### Data cleaning and validation

Used Python and PostgreSQL to clean, transform, and validate the raw datasets.

Key activities:

- Handled missing and inconsistent records.
- Separated gross sales, returns, and net quantities.
- Identified zero and negative inventory positions.
- Validated inventory valuation against quantity and unit cost.
- Joined sales and inventory data.
- Created daily demand datasets at category, store, and product levels.
- Built date-valid inventory snapshots rather than summing historical inventory records.

### Data quality findings

| Finding | Records |
|---|---:|
| Sales records matched to inventory analysis | 92,591 |
| Sales records with unknown inventory status | 33,160 |
| Inventory records with zero stock | 13,869 |
| Inventory records with negative stock | 1,380 |

**Analytical decision:** Unknown inventory and negative stock were retained as separate conditions instead of being automatically converted to zero, preventing misleading inventory recommendations.

---

## 🔍 3. Exploratory Data Analysis

The exploratory analysis focused on understanding demand patterns across products, stores, and time.

### Areas investigated

- Product and category-level demand distribution.
- Daily and monthly demand trends.
- Store-level demand variation.
- Weekday demand patterns.
- Intermittent and sparse demand.
- Returns and gross-versus-net demand.
- Inventory availability and data quality.

### Trailblazer category analysis

Selected the Scholar Footwear Trailblazer category for deeper store-level forecasting.

Created a daily store-level demand dataset containing:

- Daily gross demand.
- Returned quantities.
- Positive stock-keeping units.
- Positive inventory units.
- Inventory value.
- Inventory record availability.

The resulting dataset contained **13,120 store-day observations across 40 stores**, covering June 2025 to April 2026.

### Key analytical observations

- Demand patterns varied across stores.
- Some stores showed intermittent demand, while others displayed weekday-related patterns.
- Inventory availability was not consistently known across all sales records.
- Forecasting and inventory planning therefore required store-level analysis rather than a single overall demand estimate.

---

## 📈 4. Demand Forecasting & Statistical Model Evaluation

### Objective

Forecast daily gross demand for the Trailblazer category at individual store level.

### Forecasting methods evaluated

| Method | Approach |
|---|---|
| Naive Forecast | Uses the previous observation |
| Seasonal Naive | Uses a corresponding seasonal observation |
| Moving Average | Uses recent historical demand |
| Weekday Average | Uses historical demand for the same weekday |
| Croston's Method | Designed for intermittent demand |

These are statistical and time-series forecasting methods, evaluated as forecasting baselines.

### Forecasting methodology

Used chronological training, validation, and final test periods to avoid using future information when predicting past demand.

| Dataset | Date Range |
|---|---|
| Model fitting | June 2025 – December 2025 |
| Validation | December 2025 – February 2026 |
| Final test | February 2026 – April 2026 |

Implemented rolling one-day-ahead predictions, incorporating actual observations only after each prediction.

### Validation results

| Forecasting Method | MAE | WAPE | Bias |
|---|---:|---:|---:|
| Croston's Method | 1.456 | 90.302% | 0.107 |
| Moving Average (7D) | 1.480 | 91.853% | 0.038 |
| Weekday Average | 1.513 | 92.949% | 0.059 |
| Naive | 1.611 | 99.664% | 0.010 |
| Seasonal Naive | 1.842 | 113.162% | 0.020 |

### Store-level model selection

Selected the best-performing forecasting approach independently for each store using validation results.

| Selected Method | Number of Stores |
|---|---:|
| Weekday Average | 16 |
| Croston's Method | 13 |
| Moving Average (7D) | 6 |
| Naive | 5 |

### Final test results

| Metric | Result |
|---|---:|
| Stores evaluated | 40 |
| Macro-average MAE | 1.253 |
| Portfolio WAPE | 73.446% |
| Mean daily forecast bias | -0.075 |
| Total forecast bias | -193.740 |

### Forecast error analysis

Further analysed forecast errors to understand where predictions performed poorly.

Key findings:

- Forecast performance varied across stores.
- Friday and Saturday demand tended to be underforecast.
- Monday and Tuesday demand tended to be overforecast.
- Store-specific model selection provided a more suitable approach than applying one forecasting method to every store.

**Business implication:** Store-level forecasting can support more informed demand planning, while weekday error analysis highlights where forecasts may require further adjustment.

---

## 📦 5. Inventory Replenishment Analysis

### Business question

Which store-product combinations may require additional inventory to meet recent demand?

### Approach

Built a store-product inventory dataset using:

- 28-day historical gross demand.
- Current inventory position.
- Inventory record availability.
- Product and store information.

The resulting dataset contained:

- 3,815 unique store-product combinations.
- 40 stores.
- 253 Trailblazer products.

### Replenishment methodology

Average daily demand:

`Average Daily Demand = Gross Demand (28 Days) / 28`

Target stock:

`Target Stock = CEILING(Average Daily Demand × Coverage Days)`

Suggested replenishment:

`Replenishment = MAX(0, Target Stock − Current Stock)`

Evaluated three stock coverage scenarios: 7, 14, and 28 days.

Unknown inventory and negative stock records were excluded from automatic recommendations.

### Results

| Coverage Scenario | Replenishment Cases | Suggested Units |
|---|---:|---:|
| 7 Days | 252 | 252 |
| 14 Days | 265 | 283 |
| 28 Days | 293 | 414 |

### Key findings

Under the 28-day coverage scenario:

- 293 store-product combinations had a replenishment requirement.
- 252 cases had zero recorded stock.
- 41 cases had positive stock below the target level.
- 354 combinations had unknown inventory.
- 20 combinations had negative inventory.

**Business implication:** The analysis helps prioritise replenishment reviews and distinguish between zero-stock situations and low-stock situations.

These are calculated stock coverage recommendations, not actual purchase orders or cost-optimal order quantities.

---

## 🔄 6. Inter-Store Inventory Redistribution

### Business question

Can existing inventory in stores with low recorded demand be allocated to stores with demand and zero recorded stock?

### Methodology

Identified two groups:

**Donor stores**
- Positive current inventory.
- Zero recorded demand during the selected 90-day period.
- Zero recorded demand during the selected 28-day period.
- Retain one unit of stock as a scenario assumption.

**Receiver stores**
- Known zero current inventory.
- Positive 28-day gross demand.

Implemented a deterministic donor-receiver allocation approach, ensuring allocated units did not exceed available donor stock or receiver demand.

### Results

| Redistribution Metric | Result |
|---|---:|
| Products with donor and receiver opportunities | 58 |
| Total donor capacity | 584 units |
| Receiver demand | 260 units |
| Theoretical transfer capacity | 174 units |
| Unique allocated transfer pairs | 152 |
| Total allocated units | 174 |

### Key finding

The analysis identified **174 units of potential redistribution across 58 products**.

**Business implication:** Retailers could investigate internal stock transfers before considering additional purchases for stores with recorded demand and zero stock.

These are theoretical allocation scenarios, not completed transfers. Transportation costs, store distances, transfer permissions, and operational feasibility were not available.

---

## 💼 7. Business Impact & Decision Support

The project translates historical retail data into measurable planning outputs.

| Business Problem | Analysis Performed | Decision-Support Output |
|---|---|---|
| Uncertain demand | Store-level forecasting | Forecasts for 40 stores |
| Forecasting method selection | Statistical model comparison | Store-specific model selection |
| Potential inventory shortages | Replenishment scenarios | 414 suggested units at 28-day coverage |
| Inventory imbalance | Donor-receiver allocation | 174 potential transfer units |
| Inventory data quality | Missing and negative stock analysis | 33,160 sales records with unknown inventory status |

### Business recommendations

1. **Improve demand planning:** Use store-specific forecasting methods rather than applying one model to all locations.
2. **Prioritise replenishment:** Review products with positive demand and zero recorded inventory.
3. **Explore internal redistribution:** Investigate existing inventory before considering additional purchases.
4. **Improve inventory visibility:** Resolve unknown and negative inventory records before automating replenishment decisions.
5. **Monitor forecast errors:** Investigate weekday-specific and store-specific forecasting errors.

**Impact qualification:** The project measures analytical findings and potential operational opportunities. It does not claim realised cost savings, reduced stockouts, or increased revenue because no live intervention or before-and-after business data was available.

---

## ⚙️ 8. Technical Stack & Skills

| Technology | Application |
|---|---|
| Python | Data processing, forecasting, and analysis |
| Pandas | Data cleaning, transformation, and feature preparation |
| NumPy | Numerical operations |
| PostgreSQL | Data storage, joins, aggregations, and analytical queries |
| Matplotlib | Demand and forecast visualisations |
| Scikit-learn | Forecast evaluation and modelling utilities |

### Skills demonstrated

- Exploratory Data Analysis
- Data cleaning and validation
- SQL-based analytical modelling
- Time-series forecasting
- Statistical forecasting methods
- Chronological model validation
- MAE, WAPE, and forecast bias evaluation
- Forecast error analysis
- Inventory analytics
- Replenishment scenario modelling
- Donor-receiver allocation
- Business insight generation

---

## 📁 9. Repository Structure

```text
retail-demand-forecasting/
│
├── data/
│   └── processed/
│
├── outputs/
│   ├── inventory/
│   └── [forecasting results and visualisations]
│
├── src/
│   ├── 01_exploratory_data_analysis.py
│   ├── 02_prepare_forecasting_data.py
│   ├── 03_demand_pattern_analysis.py
│   ├── ...
│   ├── 16_store_level_forecasting.py
│   ├── 17_rolling_forecast_evaluation.py
│   ├── 18_forecast_error_analysis.py
│   │
│   ├── inventory/
│   │   ├── 19_build_inventory_dataset.py
│   │   └── 20_replenishment_model.py
│   │
│   └── load_forecasting_data.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

The repository contains Python scripts for exploratory analysis, demand forecasting, model evaluation, and inventory scenario modelling, along with their analytical outputs.

## ⚠️ 10. Limitations & Assumptions

- Historical sales are used as a proxy for demand. Actual demand may be higher when products are unavailable.
- Zero recorded sales do not necessarily indicate zero customer demand.
- Inventory data contains unknown and negative stock positions.
- Replenishment uses fixed 7-, 14-, and 28-day coverage scenarios.
- Procurement lead times, ordering costs, holding costs, minimum order quantities, and stockout penalties are unavailable.
- Redistribution uses a one-unit donor retention assumption and deterministic allocation.
- Transportation costs, store distances, and transfer permissions are not included.
- Forecasting results are specific to the selected Trailblazer category and analysis period.

The results should be interpreted as analytical findings and planning scenarios, not verified operational improvements.

---

## 🚀 11. Reproducibility

### Prerequisites

- Python 3
- PostgreSQL
- Git

### 1. Clone the repository

```bash
git clone https://github.com/saniyasayyad45/retail-demand-forecasting.git

cd retail-demand-forecasting
```

### 2. Set up the Python environment

```bash
python -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the [Retail Transactions and Stocks dataset](https://data.mendeley.com/datasets/27x8mjm8k4/1) and place the CSV files inside `data/raw/`.

### 4. Configure PostgreSQL

Create the PostgreSQL database and configure your local database credentials in a `.env` file.

Do not commit `.env` or database credentials to GitHub.

### 5. Run the inventory analysis

```bash
python src/inventory/19_build_inventory_dataset.py

python src/inventory/20_replenishment_model.py
```

**Note:** The complete workflow requires the raw dataset, a configured PostgreSQL database, and the required analytical tables. Follow the scripts in sequence when reproducing the full project.

---

**Project Focus:** Retail Data Analytics · Exploratory Data Analysis · SQL · Statistical Forecasting · Inventory Optimization · Business Analytics · Python
