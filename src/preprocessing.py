import json
import os

import numpy as np
import pandas as pd

from src.config import (
    RAW_PATH,
    RAW_CACHE_PATH,
    TRANSACTIONS_PATH,
    RETURNS_PATH,
    CUSTOMERS_PATH,
    DATASET_SUMMARY_FILE,
    REPORTS_DIR,
    PRODUCT_CODE_PATTERN,
    CUSTOMER_ID,
    FEATURES,
)


# --------------------------------------------------
# LOADING
# --------------------------------------------------

def load_raw_data():
    """
    Read both yearly sheets of the Excel file. Reading Excel is slow
    (about 40 seconds), so the combined table is cached as parquet.
    """
    if os.path.exists(RAW_CACHE_PATH):
        return pd.read_parquet(RAW_CACHE_PATH)

    sheets = pd.read_excel(
        RAW_PATH,
        sheet_name=None,
        dtype={"Invoice": str, "StockCode": str, "Description": str},
    )
    df = pd.concat(sheets.values(), ignore_index=True)

    os.makedirs(os.path.dirname(RAW_CACHE_PATH), exist_ok=True)
    df.to_parquet(RAW_CACHE_PATH, index=False)
    return df


# --------------------------------------------------
# CLEANING
# --------------------------------------------------

def clean_transactions(df):
    """
    Split raw invoice lines into clean sales and returns.

    - The two yearly sheets overlap in December 2010, so exact duplicate
      lines are removed.
    - Lines without a customer ID cannot be assigned to a customer.
    - Only real products are kept (postage, fees, manual adjustments and
      gift vouchers are not customer purchases).
    - Invoices starting with "C" are cancellations; they are kept apart
      and used to measure each customer's return rate.
    """
    df = df.rename(columns={
        "Invoice": "invoice",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "Price": "price",
        "Customer ID": CUSTOMER_ID,
        "Country": "country",
    })

    df = df.drop_duplicates()
    df = df.dropna(subset=[CUSTOMER_ID])
    df[CUSTOMER_ID] = df[CUSTOMER_ID].astype(int)

    df["invoice"] = df["invoice"].astype(str)
    df["stock_code"] = df["stock_code"].astype(str)
    df = df[df["stock_code"].str.match(PRODUCT_CODE_PATTERN)]
    df = df[df["price"] > 0]

    is_cancellation = df["invoice"].str.startswith("C")

    sales = df[~is_cancellation & (df["quantity"] > 0)].copy()
    sales["revenue"] = sales["quantity"] * sales["price"]

    returns = df[is_cancellation & (df["quantity"] < 0)].copy()
    returns["return_value"] = -returns["quantity"] * returns["price"]

    return sales, returns


# --------------------------------------------------
# CUSTOMER FEATURES
# --------------------------------------------------

def build_customer_features(sales, returns, snapshot_date):
    """
    One row per customer, using only transactions before snapshot_date.

    recency_days     days since the last purchase
    frequency        number of distinct orders
    monetary         total spend
    avg_order_value  spend per order
    tenure_days      days since the first purchase
    return_rate      value returned / value bought (0..1)
    """
    snapshot_date = pd.Timestamp(snapshot_date)
    sales = sales[sales["invoice_date"] < snapshot_date]
    returns = returns[returns["invoice_date"] < snapshot_date]

    grouped = sales.groupby(CUSTOMER_ID)
    customers = pd.DataFrame({
        "last_purchase": grouped["invoice_date"].max(),
        "first_purchase": grouped["invoice_date"].min(),
        "frequency": grouped["invoice"].nunique(),
        "monetary": grouped["revenue"].sum(),
        "country": grouped["country"].agg(lambda s: s.mode().iloc[0]),
    })

    customers["recency_days"] = (snapshot_date - customers["last_purchase"]).dt.days
    customers["tenure_days"] = (snapshot_date - customers["first_purchase"]).dt.days
    customers["avg_order_value"] = customers["monetary"] / customers["frequency"]

    returned_value = returns.groupby(CUSTOMER_ID)["return_value"].sum()
    customers["returned_value"] = returned_value.reindex(customers.index).fillna(0.0)
    customers["return_rate"] = (
        customers["returned_value"] / (customers["monetary"] + customers["returned_value"])
    ).clip(0, 1)

    customers = customers.drop(columns=["returned_value"]).reset_index()
    return customers[[CUSTOMER_ID, "country", "first_purchase", "last_purchase"] + FEATURES]


def features_from_inputs(inputs):
    """Turn the dashboard / predict.py form values into one feature row."""
    frequency = max(int(inputs["frequency"]), 1)
    monetary = max(float(inputs["monetary"]), 0.01)
    return pd.DataFrame([{
        "recency_days": max(int(inputs["recency_days"]), 0),
        "frequency": frequency,
        "monetary": monetary,
        "avg_order_value": monetary / frequency,
        "tenure_days": max(int(inputs["tenure_days"]), int(inputs["recency_days"]), 0),
        "return_rate": float(np.clip(inputs["return_rate"], 0, 1)),
    }])[FEATURES]


# --------------------------------------------------
# DATASET SUMMARY (used by the dashboard)
# --------------------------------------------------

def build_summary(raw, sales, returns, customers):
    monthly = (
        sales.set_index("invoice_date")
        .resample("MS")
        .agg({"revenue": "sum", "invoice": "nunique", CUSTOMER_ID: "nunique"})
    )
    countries = (
        sales.groupby("country")["revenue"].sum().sort_values(ascending=False).head(10)
    )
    return {
        "raw_rows": int(len(raw)),
        "clean_sales_rows": int(len(sales)),
        "return_rows": int(len(returns)),
        "customers": int(customers[CUSTOMER_ID].nunique()),
        "orders": int(sales["invoice"].nunique()),
        "products": int(sales["stock_code"].nunique()),
        "countries": int(sales["country"].nunique()),
        "total_revenue": float(sales["revenue"].sum()),
        "start_date": str(sales["invoice_date"].min().date()),
        "end_date": str(sales["invoice_date"].max().date()),
        "monthly": {
            "month": [d.strftime("%Y-%m") for d in monthly.index],
            "revenue": [float(v) for v in monthly["revenue"]],
            "orders": [int(v) for v in monthly["invoice"]],
            "customers": [int(v) for v in monthly[CUSTOMER_ID]],
        },
        "top_countries": {k: float(v) for k, v in countries.items()},
    }


if __name__ == "__main__":

    print("Loading raw data (first run reads the Excel file, about 40 seconds)...")
    raw = load_raw_data()
    print("Raw invoice lines:", raw.shape)

    sales, returns = clean_transactions(raw)
    print(f"Clean sales lines: {len(sales):,} | return lines: {len(returns):,}")

    # Snapshot = the day after the last recorded sale
    snapshot = sales["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    customers = build_customer_features(sales, returns, snapshot)
    print(f"Customers: {len(customers):,} | snapshot date: {snapshot.date()}")

    print("\nMissing values in customer features:", int(customers[FEATURES].isna().sum().sum()))
    print("\nFeature summary:")
    print(customers[FEATURES].describe().round(2).T.to_string())

    os.makedirs(REPORTS_DIR, exist_ok=True)
    sales.to_parquet(TRANSACTIONS_PATH, index=False)
    returns.to_parquet(RETURNS_PATH, index=False)
    customers.to_parquet(CUSTOMERS_PATH, index=False)

    summary = build_summary(raw, sales, returns, customers)
    with open(DATASET_SUMMARY_FILE, "w") as file:
        json.dump(summary, file, indent=4)

    print("\nSaved:", TRANSACTIONS_PATH, "|", CUSTOMERS_PATH, "|", DATASET_SUMMARY_FILE)
