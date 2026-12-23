"""
Time-based validation of the segments.

Clustering has no labels to score against, so the useful question is
business-shaped: do the segments separate customers who will keep buying
from those who won't?

1. Rebuild customer features using only data before CALIBRATION_END.
2. Refit the selected algorithm (same k) on that earlier snapshot.
3. Measure what each segment actually did in the next OUTCOME_MONTHS.
"""

import json

import pandas as pd

from src.config import (
    TRANSACTIONS_PATH,
    RETURNS_PATH,
    SELECTION_FILE,
    VALIDATION_FILE,
    VALIDATION_SUMMARY_FILE,
    CALIBRATION_END,
    OUTCOME_MONTHS,
    CUSTOMER_ID,
    FEATURES,
)
from src.pipeline import SegmentModel
from src.preprocessing import build_customer_features
from src.segments import centroids_from_labels, name_segments


def future_behaviour(sales, start, end):
    window = sales[(sales["invoice_date"] >= start) & (sales["invoice_date"] < end)]
    grouped = window.groupby(CUSTOMER_ID)
    return pd.DataFrame({
        "future_orders": grouped["invoice"].nunique(),
        "future_revenue": grouped["revenue"].sum(),
    })


if __name__ == "__main__":

    sales = pd.read_parquet(TRANSACTIONS_PATH)
    returns = pd.read_parquet(RETURNS_PATH)
    with open(SELECTION_FILE) as file:
        selection = json.load(file)

    cutoff = pd.Timestamp(CALIBRATION_END)
    window_end = cutoff + pd.DateOffset(months=OUTCOME_MONTHS)

    print(f"Calibration data: before {cutoff.date()}")
    print(f"Outcome window:   {cutoff.date()} -> {window_end.date()}")

    customers = build_customer_features(sales, returns, cutoff)
    print(f"Customers known at cutoff: {len(customers):,}")

    model = SegmentModel(selection["algorithm"], selection["k"]).fit(customers[FEATURES])
    centroids = centroids_from_labels(model.transform(customers[FEATURES]), model.labels_, FEATURES)
    names = name_segments(centroids)
    customers["segment"] = pd.Series(model.labels_).map(names).values

    outcome = future_behaviour(sales, cutoff, window_end)
    customers = customers.merge(outcome, left_on=CUSTOMER_ID, right_index=True, how="left")
    customers[["future_orders", "future_revenue"]] = customers[["future_orders", "future_revenue"]].fillna(0)
    customers["purchased_again"] = customers["future_orders"] > 0

    overall_rate = customers["purchased_again"].mean()
    total_future = customers["future_revenue"].sum()

    validation = customers.groupby("segment").agg(
        customers=(CUSTOMER_ID, "count"),
        purchase_rate=("purchased_again", "mean"),
        avg_future_orders=("future_orders", "mean"),
        avg_future_revenue=("future_revenue", "mean"),
        future_revenue=("future_revenue", "sum"),
    )
    validation["customer_share"] = validation["customers"] / validation["customers"].sum()
    validation["future_revenue_share"] = validation["future_revenue"] / total_future
    validation["lift_vs_average"] = validation["purchase_rate"] / overall_rate
    validation = validation.sort_values("purchase_rate", ascending=False).reset_index()
    validation.to_csv(VALIDATION_FILE, index=False)

    print(f"\nOverall: {overall_rate:.1%} of customers bought again in the next {OUTCOME_MONTHS} months")
    print("\n========== WHAT EACH SEGMENT DID NEXT ==========")
    shown = validation.copy()
    for col in ["purchase_rate", "customer_share", "future_revenue_share"]:
        shown[col] = (shown[col] * 100).round(1).astype(str) + "%"
    shown["avg_future_revenue"] = shown["avg_future_revenue"].round(0)
    shown["lift_vs_average"] = shown["lift_vs_average"].round(2)
    print(shown[["segment", "customers", "customer_share", "purchase_rate", "lift_vs_average",
                 "avg_future_revenue", "future_revenue_share"]].to_string(index=False))

    best = validation.iloc[0]
    worst = validation.iloc[-1]
    summary = {
        "calibration_end": str(cutoff.date()),
        "window_end": str(window_end.date()),
        "customers": int(len(customers)),
        "overall_purchase_rate": float(overall_rate),
        "best_segment": best["segment"],
        "best_purchase_rate": float(best["purchase_rate"]),
        "worst_segment": worst["segment"],
        "worst_purchase_rate": float(worst["purchase_rate"]),
        "best_vs_worst_ratio": float(best["purchase_rate"] / max(worst["purchase_rate"], 1e-9)),
    }
    with open(VALIDATION_SUMMARY_FILE, "w") as file:
        json.dump(summary, file, indent=4)

    print(f"\n{best['segment']} bought again {summary['best_vs_worst_ratio']:.1f}x as often as "
          f"{worst['segment']}.")
    print("Validation saved to", VALIDATION_FILE)
