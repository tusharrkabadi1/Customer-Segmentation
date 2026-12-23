"""
Turn cluster numbers into business segment names.

Clusters are named from their average *scaled* features, so the rules
work for any number of clusters and any algorithm:

    value   = orders + total spend (higher is better)
    active  = minus recency        (higher means bought recently)
    loyalty = tenure               (higher means a long-standing customer)
    returns = return rate          (a cluster can be defined by heavy returns)
"""

import re

import pandas as pd

SEGMENT_ACTIONS = {
    "Champions": "Reward and retain: VIP perks, early access to new ranges, referral asks.",
    "Loyal Regulars": "Grow basket size: cross-sell related products and volume discounts.",
    "At-Risk High Value": "Win back now: personal outreach and a time-limited offer before they lapse.",
    "New Customers": "Onboard: welcome series and a second-order incentive to build the habit.",
    "Occasional Buyers": "Nudge: seasonal campaigns and reminders around their past categories.",
    "Lapsed Customers": "Low-cost reactivation: occasional broad campaigns; don't overspend here.",
    "High-Return Customers": "Fix the cause: review return reasons, product descriptions and sizing; avoid blanket discounts.",
}

# A cluster whose average return rate is this many standard deviations
# above the mean is defined by its returns, not by its spending.
HIGH_RETURN_Z = 1.0


def name_segments(scaled_centroids):
    """
    scaled_centroids: DataFrame (one row per cluster) of mean scaled values
    with columns recency_days, frequency, monetary, tenure_days, return_rate.
    Returns {cluster_id: segment_name} with every name unique.
    """
    c = scaled_centroids
    value = c["frequency"] + c["monetary"]
    active = -c["recency_days"]
    loyalty = c["tenure_days"]

    names = {}
    remaining = list(c.index)

    def take(name, scores):
        best = scores.loc[remaining].idxmax()
        names[best] = name
        remaining.remove(best)

    # Best customers: high value and recently active
    take("Champions", value + 0.5 * active)

    # Defined by heavy returns rather than by how much they spend
    if remaining and "return_rate" in c.columns:
        returns = c["return_rate"].loc[remaining]
        if returns.max() >= HIGH_RETURN_Z:
            take("High-Return Customers", c["return_rate"])

    # Least engaged: low value and long gone
    if remaining:
        take("Lapsed Customers", -(value + active))

    # High value but drifting away
    if remaining:
        drifting = (value - active).loc[remaining]
        if (value.loc[remaining] > 0).any() and (active.loc[remaining] < 0).any():
            take("At-Risk High Value", drifting)

    # Recently acquired: active but short history
    if remaining:
        take("New Customers", active - loyalty)

    # Everything else: split by value
    for cluster in list(remaining):
        base = "Loyal Regulars" if value[cluster] > 0 else "Occasional Buyers"
        name = base
        n = 2
        while name in names.values():
            name = f"{base} {'I' * n}"
            n += 1
        names[cluster] = name
        remaining.remove(cluster)

    return names


def action_for(segment_name):
    """Recommended action; numbered duplicates share the base action."""
    base = re.sub(r"\s+I+$", "", segment_name)
    return SEGMENT_ACTIONS.get(base, "")


def segment_profiles(customers, labels_col="segment"):
    """Average raw behaviour, size and revenue share per segment."""
    total_revenue = customers["monetary"].sum()
    profile = customers.groupby(labels_col).agg(
        customers=("customer_id", "count"),
        recency_days=("recency_days", "median"),
        frequency=("frequency", "median"),
        monetary=("monetary", "median"),
        avg_order_value=("avg_order_value", "median"),
        tenure_days=("tenure_days", "median"),
        return_rate=("return_rate", "mean"),
        revenue=("monetary", "sum"),
    )
    profile["customer_share"] = profile["customers"] / profile["customers"].sum()
    profile["revenue_share"] = profile["revenue"] / total_revenue
    profile["action"] = [action_for(name) for name in profile.index]
    return profile.sort_values("revenue", ascending=False).reset_index()


def centroids_from_labels(scaled, labels, columns):
    """Mean of each scaled feature per cluster."""
    frame = pd.DataFrame(scaled, columns=columns)
    frame["cluster"] = labels
    return frame.groupby("cluster").mean()
