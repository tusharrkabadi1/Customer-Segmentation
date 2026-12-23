# Customer Segmentation & Analytics

### Behaviour-Based Customer Segments with Time-Based Validation

A machine learning application that groups the customers of a UK online retailer into actionable segments by how recently, how often and how much they buy. It compares three clustering algorithms, names each segment automatically, recommends a marketing action for each, and checks that the segments genuinely predict future purchasing. An interactive Streamlit dashboard presents the results and assigns new customers to a segment.

---

## Project Overview

Most online retailers earn the bulk of their revenue from a small group of customers, while many others buy once and never return. Treating every customer the same wastes marketing budget: loyal customers get discounts they don't need, and drifting customers get no attention until they're gone.

This project uses the **Online Retail II** dataset to:

- Clean 1.07 million raw invoice lines into reliable customer purchase histories
- Engineer six behavioural features per customer (recency, frequency, spend, order value, tenure, returns)
- Compare K-Means, Gaussian Mixture and agglomerative clustering for 2 to 8 segments
- Name the segments automatically and attach a recommended action to each
- Validate the segments on a later time period they never saw
- Provide an interactive dashboard for exploring segments and assigning new customers

---

## Dashboard Screenshots

### 1. Overview
Business KPIs, monthly revenue and the top markets.

![Overview](screenshots/1_overview.png)

### 2. Segments
Each segment's share of customers and revenue, profile cards with recommended actions, segment "fingerprints" and a PCA projection.

![Segments](screenshots/2_segments.png)

### 3. Segment a Customer
Enter a customer's purchase history and the trained model assigns a segment and an action.

![Segment a Customer](screenshots/3_segment-a-customer.png)

### 4. Model Selection
Silhouette and Davies-Bouldin scores for every algorithm and segment count, and why the final model was chosen.

![Model Selection](screenshots/4_model-selection.png)

### 5. Validation
What each segment actually did in the six months after the segments were built.

![Validation](screenshots/5_validation.png)

### 6. About
Data, features, method and limitations.

![About](screenshots/6_about.png)

---

## Key Features

- Careful cleaning: duplicates from overlapping yearly sheets, non-product codes (postage, fees, adjustments), cancellations and missing customers
- Six behavioural features, with log transforms only where they reduce skew
- Three clustering algorithms compared across 2–8 segments with three quality metrics
- Stability check: segments re-fitted on random 80% samples to confirm they are reproducible
- Automatic, rule-based segment naming with a recommended marketing action per segment
- Time-based validation: segments built on earlier data, judged on later behaviour
- Interactive dashboard with a consistent, colour-blind-checked design

---

## Machine Learning Approach

| Algorithm | Why it was tried |
|---|---|
| **K-Means** | Fast, simple and widely used for customer segmentation; assumes compact, round clusters |
| **Gaussian Mixture** | Allows elongated, overlapping clusters and soft membership |
| **Agglomerative (Ward)** | Builds clusters bottom-up without random initialisation |

Each was evaluated with:

- **Silhouette score** (higher is better): how much closer customers are to their own segment than to the next one
- **Davies-Bouldin index** (lower is better): how compact and well separated the segments are
- **Calinski-Harabasz score** (higher is better): between-segment versus within-segment spread
- **Stability**: adjusted Rand index between the full model and models re-fitted on random 80% samples

The final choice was limited to **3–6 segments**. Two segments only separate big customers from small ones, which isn't useful for marketing, and more than six is hard for a team to act on.

---

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Plotly and Matplotlib
- Streamlit
- PyArrow (Parquet) and OpenPyXL (Excel)
- Joblib
- Pytest

---

## Dataset

**Online Retail II** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii).

- 1,067,371 invoice lines from a UK-based online gift retailer, many of whose customers are wholesalers
- December 2009 to December 2011, in two yearly Excel sheets
- After cleaning: **776,577 sales lines**, **17,586 return lines**, **5,852 customers**, **36,594 orders**, **£17.1M revenue**

The data is not included in this repository. Download `online_retail_II.xlsx` from the link above and place it in `data/raw/`.

| Feature | Meaning |
|---|---|
| `recency_days` | Days since the customer's last purchase |
| `frequency` | Number of distinct orders |
| `monetary` | Total spend (£) |
| `avg_order_value` | Spend per order (£) |
| `tenure_days` | Days since the first purchase |
| `return_rate` | Share of purchased value later returned |

---

## Model Performance

Comparison at four segments (full results for 2–8 segments are in `reports/model_comparison.csv`):

| Algorithm | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---|---|---|
| **K-Means** | **0.275** | **1.271** | **1,978** |
| Agglomerative (Ward) | 0.230 | 1.361 | 1,550 |
| Gaussian Mixture | 0.166 | 2.154 | 1,132 |

**Selected model: K-Means with 4 segments.** It had the best silhouette among 3–6 segments, the best Davies-Bouldin score, and was highly stable (adjusted Rand index **0.97 ± 0.01** across 10 resamples). A silhouette near 0.3 is typical for real customer data, where behaviour is a continuum rather than neatly separated groups.

### The segments

| Segment | Customers | Share of revenue | Median last order | Median orders | Median spend | Recommended action |
|---|---|---|---|---|---|---|
| **Champions** | 1,733 (30%) | **82%** | 26 days | 10 | £3,691 | Reward and retain: VIP perks, early access, referrals |
| **New Customers** | 1,375 (23%) | 7% | 36 days | 2 | £610 | Onboard: welcome series and a second-order incentive |
| **High-Return Customers** | 715 (12%) | 5% | 245 days | 3 | £851 | Fix the cause: review return reasons and product information |
| **Lapsed Customers** | 2,029 (35%) | 6% | 397 days | 2 | £364 | Low-cost reactivation only |

High-Return Customers return on average 10.7% of what they buy, against about 1% for other customers. That, rather than spending level, is what defines them.

### Time-based validation

Segments were rebuilt using only data before **10 June 2011**, then compared with what customers actually did over the **next six months**:

| Segment | Bought again | Lift vs average | Avg spend next 6 months | Share of next 6 months' revenue |
|---|---|---|---|---|
| Champions | **82.3%** | 1.58× | £2,349 | **78.2%** |
| New Customers | 48.0% | 0.92× | £359 | 10.4% |
| High-Return Customers | 40.8% | 0.78× | £266 | 3.4% |
| Lapsed Customers | 30.2% | 0.58× | £234 | 8.0% |

On average, 52.0% of customers bought again. Champions bought again **2.7× as often** as Lapsed Customers, so the segments capture real differences in future behaviour, not just a description of the past.

---

## Project Architecture

```text
customer-segmentation/
├── app.py                      # Streamlit dashboard
├── requirements.txt
├── README.md
├── .streamlit/config.toml      # Dashboard theme
├── data/
│   ├── raw/                    # online_retail_II.xlsx (not committed)
│   └── processed/              # Cleaned transactions and customer features (not committed)
├── models/
│   ├── segmentation_model.pkl  # Preprocessing + K-Means
│   └── segment_names.json      # Cluster number -> segment name
├── reports/
│   ├── figures/                # EDA charts
│   ├── model_comparison.csv
│   ├── model_selection.json
│   ├── segment_profiles.csv
│   ├── customer_segments.csv
│   ├── segment_validation.csv
│   └── dataset_summary.json
├── screenshots/
├── src/
│   ├── config.py               # Paths, features and settings
│   ├── preprocessing.py        # Cleaning and customer features
│   ├── eda.py                  # Exploratory analysis and figures
│   ├── pipeline.py             # Feature scaling and clustering models
│   ├── segments.py             # Segment naming, actions and profiles
│   ├── train.py                # Model comparison, selection and saving
│   ├── evaluation.py           # Time-based validation
│   ├── predict.py              # Assign a new customer to a segment
│   └── theme.py                # Shared dashboard design system
└── tests/
    └── test_preprocessing.py
```

---

## Installation and Setup

### 1. Clone the repository

```powershell
git clone https://github.com/tusharrkabadi1/Customer-Segmentation.git
cd Customer-Segmentation
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Add the dataset

Download `online_retail_II.xlsx` from the [UCI repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and place it in `data/raw/`.

---

## Usage

Run the pipeline in order, then launch the dashboard:

```powershell
python -m src.preprocessing   # clean data and build customer features (first run ~1 min)
python -m src.eda             # exploratory analysis and figures
python -m src.train           # compare algorithms, select and save the model
python -m src.evaluation      # time-based validation
python -m src.predict         # example segment assignments
python -m pytest              # run the tests
streamlit run app.py          # open the dashboard
```

---

## Limitations

- Many customers are wholesalers, so the segments may not transfer directly to retail consumers.
- Silhouette scores are moderate (about 0.28): buying behaviour forms a continuum, so customers near segment boundaries could reasonably belong to either side.
- Validation covers a single six-month window that includes the November–December peak.
- Product categories are not used; the segments describe *how* customers buy, not *what* they buy.

---

## Future Improvements

- Add product-category preferences from item descriptions to describe *what* each segment buys
- Predict customer lifetime value per segment (e.g. BG/NBD and Gamma-Gamma models)
- Track how customers move between segments over time
- Re-validate over several rolling windows rather than one
- Deploy the dashboard to Streamlit Community Cloud
