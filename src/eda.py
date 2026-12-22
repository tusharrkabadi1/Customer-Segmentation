import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import TRANSACTIONS_PATH, CUSTOMERS_PATH, FIGURES_DIR, FEATURES, FEATURE_LABELS

SURFACE = "#151b23"
GRID = "#262f3a"
TEXT = "#eef2f6"
MUTED = "#9aa7b4"
BLUE = "#338ced"


def styled_axes(figsize=(10, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, name), dpi=140, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":

    sales = pd.read_parquet(TRANSACTIONS_PATH)
    customers = pd.read_parquet(CUSTOMERS_PATH)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Sales lines: {len(sales):,}")
    print(f"Customers: {customers['customer_id'].nunique():,}")
    print(f"Orders: {sales['invoice'].nunique():,}")
    print(f"Period: {sales['invoice_date'].min().date()} -> {sales['invoice_date'].max().date()}")
    print(f"Total revenue: GBP {sales['revenue'].sum():,.0f}")

    print("\n========== REVENUE CONCENTRATION ==========")
    spend = customers["monetary"].sort_values(ascending=False)
    top_10_share = spend.head(int(len(spend) * 0.10)).sum() / spend.sum()
    top_1_share = spend.head(int(len(spend) * 0.01)).sum() / spend.sum()
    print(f"Top 1% of customers -> {top_1_share:.1%} of revenue")
    print(f"Top 10% of customers -> {top_10_share:.1%} of revenue")

    print("\n========== ONE-TIME BUYERS ==========")
    print(f"Customers with a single order: {(customers['frequency'] == 1).mean():.1%}")

    print("\n========== TOP COUNTRIES BY REVENUE ==========")
    print(sales.groupby("country")["revenue"].sum().sort_values(ascending=False).head(8).round(0).to_string())

    print("\n========== FEATURE SKEWNESS (raw -> log) ==========")
    for col in FEATURES:
        raw_skew = customers[col].skew()
        log_skew = np.log1p(customers[col]).skew()
        print(f"{col:<18} {raw_skew:>8.2f} -> {log_skew:>6.2f}")

    print("\n========== FEATURE CORRELATIONS (log scale) ==========")
    print(np.log1p(customers[FEATURES]).corr().round(2).to_string())

    # Monthly revenue
    monthly = sales.set_index("invoice_date").resample("MS")["revenue"].sum()
    fig, ax = styled_axes((11, 4.5))
    ax.plot(monthly.index, monthly.values / 1000, color=BLUE, linewidth=2)
    ax.set_title("Monthly revenue (GBP thousands)")
    save(fig, "monthly_revenue.png")

    # Feature distributions on log scale
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    fig.patch.set_facecolor(SURFACE)
    for ax, col in zip(axes.ravel(), FEATURES):
        ax.set_facecolor(SURFACE)
        ax.hist(np.log1p(customers[col]), bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
        ax.set_title(f"log(1 + {FEATURE_LABELS[col]})", color=TEXT, fontsize=10)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(GRID)
    save(fig, "feature_distributions.png")

    # Revenue concentration (Lorenz-style curve)
    cumulative = spend.cumsum().values / spend.sum()
    share_customers = np.arange(1, len(spend) + 1) / len(spend)
    fig, ax = styled_axes((7, 5))
    ax.plot(share_customers * 100, cumulative * 100, color=BLUE, linewidth=2)
    ax.set_xlabel("Top % of customers")
    ax.set_ylabel("% of total revenue")
    ax.set_title("Revenue concentration")
    save(fig, "revenue_concentration.png")

    print("\nEDA figures saved to", FIGURES_DIR)
