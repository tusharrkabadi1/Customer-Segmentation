import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config import (
    MODEL_FILE,
    SEGMENT_NAMES_FILE,
    DATASET_SUMMARY_FILE,
    COMPARISON_FILE,
    SELECTION_FILE,
    SEGMENTS_FILE,
    PROFILES_FILE,
    VALIDATION_FILE,
    VALIDATION_SUMMARY_FILE,
    FEATURES,
    FEATURE_LABELS,
)
from src.preprocessing import features_from_inputs
from src.segments import action_for
from src import theme
from src.theme import SERIES, TEXT_MUTED, GRID, SURFACE, show_chart


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Customer Segments | Retail Analytics",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)
ACCENT = SERIES[0]
theme.inject_css(ACCENT)

# Fixed colour per segment, so a segment keeps its colour on every chart
SEGMENT_ORDER = ["Champions", "New Customers", "High-Return Customers", "Lapsed Customers",
                 "At-Risk High Value", "Loyal Regulars", "Occasional Buyers"]
SEGMENT_COLORS = {name: SERIES[i] for i, name in enumerate(SEGMENT_ORDER)}

PRESETS = {
    "Frequent recent buyer": dict(recency_days=7, frequency=25, monetary=9000.0, tenure_days=650, return_rate=0.01),
    "Joined last month": dict(recency_days=10, frequency=1, monetary=250.0, tenure_days=30, return_rate=0.0),
    "Not seen for a year": dict(recency_days=380, frequency=2, monetary=300.0, tenure_days=600, return_rate=0.0),
    "Returns a lot": dict(recency_days=200, frequency=4, monetary=900.0, tenure_days=500, return_rate=0.25),
}


# =========================================================
# DATA LOADING
# =========================================================
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_FILE)
    with open(SEGMENT_NAMES_FILE) as file:
        names = {int(k): v for k, v in json.load(file).items()}
    return model, names


@st.cache_data
def load_json(path):
    with open(path) as file:
        return json.load(file)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def color_of(segment):
    return SEGMENT_COLORS.get(segment, SERIES[-1])


def money(value):
    if value >= 1e6:
        return f"£{value / 1e6:.1f}M"
    if value >= 1e3:
        return f"£{value / 1e3:.1f}k"
    return f"£{value:,.0f}"


def pct(value, digits=0):
    return f"{value * 100:.{digits}f}%"


def wrap(label):
    """Two-line axis label, so long names stay horizontal."""
    words = label.split(" ")
    if len(words) < 2:
        return label
    half = (len(words) + 1) // 2
    return " ".join(words[:half]) + "<br>" + " ".join(words[half:])


def view_data(frame, label="View data"):
    with st.expander(label):
        st.dataframe(frame, width="stretch", hide_index=True)


try:
    model, segment_names = load_model()
    summary = load_json(DATASET_SUMMARY_FILE)
    selection = load_json(SELECTION_FILE)
    validation_summary = load_json(VALIDATION_SUMMARY_FILE)
    comparison = load_csv(COMPARISON_FILE)
    segments = load_csv(SEGMENTS_FILE)
    profiles = load_csv(PROFILES_FILE)
    validation = load_csv(VALIDATION_FILE)
except FileNotFoundError as error:
    st.error(
        f"Missing file: {error.filename}. Run the pipeline first: "
        "`python -m src.preprocessing`, `python -m src.train`, `python -m src.evaluation`."
    )
    st.stop()

ordered_segments = [s for s in SEGMENT_ORDER if s in profiles["segment"].values]
profiles = profiles.set_index("segment").loc[ordered_segments].reset_index()


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## Model")
    st.markdown(f"**{selection['algorithm']}** · {selection['k']} segments")
    st.caption(
        f"Silhouette {selection['silhouette']:.3f} · "
        f"stability {selection['stability_ari_mean']:.2f} ARI"
    )
    st.markdown("## Data")
    st.markdown(f"{summary['customers']:,} customers · {summary['orders']:,} orders")
    st.caption(f"{summary['start_date']} → {summary['end_date']} · UK online retailer")
    st.markdown("## Segments")
    for name in ordered_segments:
        st.markdown(
            f'<span style="color:{color_of(name)}">●</span> {name}',
            unsafe_allow_html=True,
        )
    st.markdown("---")
    st.caption("Online Retail II dataset (UCI Machine Learning Repository).")


# =========================================================
# HERO AND KPIs
# =========================================================
theme.hero(
    "Customer Intelligence",
    "Customer Segmentation & Analytics",
    "Groups 5,800+ customers of a UK online retailer by how recently, how often and how much "
    "they buy, then checks that the segments really predict future purchasing.",
    chips=["K-Means · 4 segments", "RFM + tenure + returns", "Time-based validation", "Scikit-learn"],
)

champions = profiles.set_index("segment").loc["Champions"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers", f"{summary['customers']:,}")
k2.metric("Revenue analysed", money(summary["total_revenue"]))
k3.metric("Champions' revenue share", pct(champions["revenue_share"]),
          f"from {pct(champions['customer_share'])} of customers", delta_color="off")
k4.metric("Repeat-purchase lift", f"{validation_summary['best_vs_worst_ratio']:.1f}×",
          "Champions vs Lapsed", delta_color="off")

overview_tab, segments_tab, score_tab, model_tab, validation_tab, about_tab = st.tabs(
    ["Overview", "Segments", "Segment a Customer", "Model Selection", "Validation", "About"]
)


# =========================================================
# OVERVIEW
# =========================================================
with overview_tab:
    theme.section("Business at a glance", "Clean sales after removing cancellations, fees and duplicate lines")

    monthly = pd.DataFrame(summary["monthly"])
    col1, col2 = st.columns([1.6, 1])
    with col1:
        fig = go.Figure(go.Scatter(
            x=monthly["month"], y=monthly["revenue"], mode="lines",
            line=dict(color=ACCENT, width=2), name="Revenue",
            hovertemplate="%{x}<br>£%{y:,.0f}<extra></extra>",
        ))
        fig.update_layout(title="Monthly revenue", yaxis_tickprefix="£", showlegend=False)
        show_chart(fig, 360)
    with col2:
        countries = pd.Series(summary["top_countries"]).sort_values().tail(8)
        fig = go.Figure(go.Bar(
            x=countries.values, y=countries.index, orientation="h", marker_color=ACCENT,
            hovertemplate="%{y}<br>£%{x:,.0f}<extra></extra>",
        ))
        fig.update_layout(title="Top countries by revenue", xaxis_type="log", xaxis_tickprefix="£")
        show_chart(fig, 360)

    theme.callout(
        "Revenue is highly concentrated: the top 10% of customers bring in about two-thirds "
        "of sales, and the November peaks show strong seasonality. Treating every customer "
        "the same wastes marketing budget, which is the case for segmentation."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Orders", f"{summary['orders']:,}")
    c2.metric("Products", f"{summary['products']:,}")
    c3.metric("Countries", f"{summary['countries']}")
    c4.metric("Return lines", f"{summary['return_rows']:,}")
    view_data(monthly.rename(columns={"month": "Month", "revenue": "Revenue (£)",
                                      "orders": "Orders", "customers": "Active customers"}))


# =========================================================
# SEGMENTS
# =========================================================
with segments_tab:
    theme.section("Who the segments are", "Each segment's share of customers compared with its share of revenue")

    fig = go.Figure()
    fig.add_bar(y=profiles["segment"], x=profiles["customer_share"] * 100, orientation="h",
                name="Share of customers", marker_color=SERIES[0],
                hovertemplate="%{y}<br>%{x:.1f}% of customers<extra></extra>")
    fig.add_bar(y=profiles["segment"], x=profiles["revenue_share"] * 100, orientation="h",
                name="Share of revenue", marker_color=SERIES[1],
                hovertemplate="%{y}<br>%{x:.1f}% of revenue<extra></extra>")
    fig.update_layout(barmode="group", xaxis_ticksuffix="%", yaxis_autorange="reversed",
                      title="Customers vs revenue by segment", bargroupgap=0.08)
    show_chart(fig, 340)

    cols = st.columns(len(profiles))
    for col, (_, row) in zip(cols, profiles.iterrows()):
        with col:
            theme.card(
                f'<span style="color:{color_of(row["segment"])}">●</span> {row["segment"]}',
                f"<b>{int(row['customers']):,}</b> customers · <b>{pct(row['revenue_share'])}</b> of revenue<br>"
                f"Last order <b>{int(row['recency_days'])}</b> days ago · <b>{int(row['frequency'])}</b> orders · "
                f"<b>{money(row['monetary'])}</b> spend (medians)<br><br>"
                f"<span style='color:{TEXT_MUTED}'>{row['action']}</span>",
            )

    theme.section("Segment fingerprints", "Average of each scaled feature: blue is below the customer average, red above")
    centroids = pd.DataFrame(selection["scaled_centroids"]).T.loc[ordered_segments, FEATURES]
    fig = go.Figure(go.Heatmap(
        z=centroids.values, x=[wrap(FEATURE_LABELS[f]) for f in FEATURES], y=centroids.index,
        colorscale=[[0, "#2370cd"], [0.5, "#383838"], [1, "#eb6263"]], zmid=0, zmin=-2, zmax=2,
        text=np.round(centroids.values, 2), texttemplate="%{text}", textfont=dict(color="#ffffff", size=12),
        xgap=2, ygap=2, colorbar=dict(title="σ", thickness=10, outlinewidth=0),
        hovertemplate="%{y}<br>%{x}: %{z:.2f} σ<extra></extra>",
    ))
    fig.update_layout(yaxis_autorange="reversed", xaxis_tickangle=0, xaxis_side="bottom")
    show_chart(fig, 320)

    theme.section("Where customers sit", "Two-dimensional projection (PCA) of the scaled features, one panel per segment")
    sample = segments.sample(min(len(segments), 4000), random_state=1)
    variance = selection["pca_explained_variance"]
    fig = make_subplots(rows=1, cols=len(ordered_segments), subplot_titles=ordered_segments,
                        shared_yaxes=True, horizontal_spacing=0.02)
    for i, name in enumerate(ordered_segments, start=1):
        others = sample[sample["segment"] != name]
        mine = sample[sample["segment"] == name]
        fig.add_scattergl(x=others["pc1"], y=others["pc2"], mode="markers", row=1, col=i,
                          marker=dict(size=4, color="#3a4552", line=dict(width=0)),
                          hoverinfo="skip", showlegend=False)
        fig.add_scattergl(x=mine["pc1"], y=mine["pc2"], mode="markers", row=1, col=i,
                          marker=dict(size=5, color=color_of(name), opacity=0.85, line=dict(width=0)),
                          name=name, showlegend=False,
                          customdata=mine[["customer_id", "frequency", "monetary"]],
                          hovertemplate="Customer %{customdata[0]}<br>%{customdata[1]} orders · "
                                        "£%{customdata[2]:,.0f}<extra></extra>")
    fig.update_annotations(font=dict(color=TEXT_MUTED, size=12))
    fig.update_xaxes(showticklabels=False, title=None)
    fig.update_yaxes(showticklabels=False)
    fig.update_layout(margin=dict(t=40))
    show_chart(fig, 300)
    st.caption(f"The two components explain {sum(variance) * 100:.0f}% of the variance in the six features.")

    view_data(profiles.assign(
        customer_share=lambda d: (d["customer_share"] * 100).round(1),
        revenue_share=lambda d: (d["revenue_share"] * 100).round(1),
        return_rate=lambda d: (d["return_rate"] * 100).round(1),
        monetary=lambda d: d["monetary"].round(0),
        avg_order_value=lambda d: d["avg_order_value"].round(0),
        revenue=lambda d: d["revenue"].round(0),
    ).rename(columns={
        "segment": "Segment", "customers": "Customers", "recency_days": "Median recency (days)",
        "frequency": "Median orders", "monetary": "Median spend (£)", "avg_order_value": "Median order value (£)",
        "tenure_days": "Median tenure (days)", "return_rate": "Avg return rate (%)", "revenue": "Revenue (£)",
        "customer_share": "Customers (%)", "revenue_share": "Revenue (%)", "action": "Recommended action",
    }), "View segment profile table")


# =========================================================
# SEGMENT A CUSTOMER
# =========================================================
with score_tab:
    theme.section("Assign a customer to a segment", "Enter a customer's purchase history; the trained model places them in a segment")

    preset_name = st.selectbox("Start from an example", list(PRESETS))
    preset = PRESETS[preset_name]

    with st.form("segment_form"):
        a, b, c = st.columns(3)
        recency = a.number_input("Days since last purchase", 0, 740, preset["recency_days"])
        frequency = b.number_input("Number of orders", 1, 400, preset["frequency"])
        monetary = c.number_input("Total spend (£)", 1.0, 600000.0, preset["monetary"], step=50.0)
        d, e, _ = st.columns(3)
        tenure = d.number_input("Days since first purchase", 0, 740, preset["tenure_days"])
        return_rate = e.slider("Share of spend returned", 0.0, 0.8, float(preset["return_rate"]), 0.01)
        submitted = st.form_submit_button("Assign segment")

    inputs = dict(recency_days=recency, frequency=frequency, monetary=monetary,
                  tenure_days=tenure, return_rate=return_rate)
    row = features_from_inputs(inputs)
    cluster = int(model.predict(row)[0])
    segment = segment_names[cluster]

    left, right = st.columns([1, 1.4])
    with left:
        st.markdown(
            f'<div class="card"><div class="card-title">Assigned segment</div>'
            f'<div style="font-size:1.7rem;font-weight:700;color:{color_of(segment)};margin:6px 0 10px 0">'
            f'● {segment}</div><div class="card-body">{action_for(segment)}</div></div>',
            unsafe_allow_html=True,
        )
    with right:
        typical = profiles.set_index("segment").loc[segment]
        compare = pd.DataFrame({
            "Measure": ["Days since last purchase", "Number of orders", "Total spend (£)", "Days since first purchase"],
            "This customer": [recency, frequency, round(monetary), tenure],
            f"Typical {segment} (median)": [int(typical["recency_days"]), int(typical["frequency"]),
                                            round(typical["monetary"]), int(typical["tenure_days"])],
        })
        st.dataframe(compare, width="stretch", hide_index=True)
    st.caption("Values outside the training range (e.g. extreme spend) are still assigned, but less reliably.")


# =========================================================
# MODEL SELECTION
# =========================================================
with model_tab:
    theme.section("Choosing the algorithm and number of segments",
                  "Three algorithms tried with 2 to 8 segments on the same scaled features")

    algorithms = list(comparison["Algorithm"].unique())
    col1, col2 = st.columns(2)
    for col, metric, note in [
        (col1, "Silhouette", "Higher is better: customers sit closer to their own segment than to others"),
        (col2, "Davies-Bouldin", "Lower is better: segments are compact and well separated"),
    ]:
        with col:
            fig = go.Figure()
            for i, algorithm in enumerate(algorithms):
                data = comparison[comparison["Algorithm"] == algorithm]
                fig.add_scatter(x=data["k"], y=data[metric], mode="lines+markers", name=algorithm,
                                line=dict(color=SERIES[i], width=2), marker=dict(size=8),
                                hovertemplate=f"{algorithm}<br>k=%{{x}}: %{{y:.3f}}<extra></extra>")
            fig.add_vline(x=selection["k"], line=dict(color=GRID, width=1))
            fig.update_layout(title=metric, xaxis_title="Number of segments (k)", xaxis_dtick=1)
            show_chart(fig, 340)
            st.caption(note)

    theme.callout(
        f"<b>Selected: {selection['algorithm']} with {selection['k']} segments.</b> It has the best "
        f"silhouette ({selection['silhouette']:.3f}) among 3 to 6 segments. Two segments score slightly higher "
        f"but only split big from small customers, which isn't actionable. Refitting on random 80% samples "
        f"reproduces the same segments (adjusted Rand index {selection['stability_ari_mean']:.2f}), so they aren't "
        f"an artefact of one random start. Silhouette around 0.25–0.3 is typical for real customer data, where "
        f"behaviour forms a continuum rather than perfectly separate groups."
    )
    view_data(comparison.round(3), "View full comparison table")


# =========================================================
# VALIDATION
# =========================================================
with validation_tab:
    theme.section(
        "Do the segments predict what customers do next?",
        f"Segments rebuilt from data before {validation_summary['calibration_end']}, then compared with "
        f"actual purchases up to {validation_summary['window_end']}",
    )

    ordered_validation = validation.set_index("segment").loc[
        [s for s in SEGMENT_ORDER if s in validation["segment"].values]].reset_index()
    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Bar(
            x=[wrap(s) for s in ordered_validation["segment"]], y=ordered_validation["purchase_rate"] * 100,
            marker_color=[color_of(s) for s in ordered_validation["segment"]],
            text=[pct(v) for v in ordered_validation["purchase_rate"]], textposition="outside",
            textfont=dict(color="#eef2f6"),
            hovertemplate="%{x}<br>%{y:.1f}% bought again<extra></extra>",
        ))
        fig.add_hline(y=validation_summary["overall_purchase_rate"] * 100,
                      line=dict(color=TEXT_MUTED, width=1),
                      annotation_text=f"All customers {pct(validation_summary['overall_purchase_rate'])}",
                      annotation_font_color=TEXT_MUTED, annotation_position="top right")
        fig.update_layout(title="Bought again within 6 months", yaxis_ticksuffix="%",
                          yaxis_range=[0, 100], showlegend=False, xaxis_tickangle=0)
        show_chart(fig, 360)
    with col2:
        fig = go.Figure(go.Bar(
            x=[wrap(s) for s in ordered_validation["segment"]], y=ordered_validation["avg_future_revenue"],
            marker_color=[color_of(s) for s in ordered_validation["segment"]],
            text=[money(v) for v in ordered_validation["avg_future_revenue"]], textposition="outside",
            textfont=dict(color="#eef2f6"),
            hovertemplate="%{x}<br>£%{y:,.0f} per customer<extra></extra>",
        ))
        fig.update_layout(title="Average spend in the next 6 months", yaxis_tickprefix="£",
                          showlegend=False, xaxis_tickangle=0,
                          yaxis_range=[0, ordered_validation["avg_future_revenue"].max() * 1.15])
        show_chart(fig, 360)

    best = ordered_validation.set_index("segment").loc[validation_summary["best_segment"]]
    theme.callout(
        f"<b>{validation_summary['best_segment']}</b> bought again at "
        f"{pct(validation_summary['best_purchase_rate'])}, {validation_summary['best_vs_worst_ratio']:.1f}× the rate of "
        f"<b>{validation_summary['worst_segment']}</b> ({pct(validation_summary['worst_purchase_rate'])}), and produced "
        f"{pct(best['future_revenue_share'])} of the next six months' revenue. The segments were built without "
        f"seeing that future period, so this is genuine evidence they capture real behaviour."
    )
    view_data(validation.round(3), "View validation table")


# =========================================================
# ABOUT
# =========================================================
with about_tab:
    c1, c2 = st.columns(2)
    with c1:
        theme.card("Data", (
            "Online Retail II (UCI): 1.07M invoice lines from a UK gift retailer selling mainly to "
            "wholesalers, December 2009 to December 2011. Cleaning removed lines without a customer, "
            "duplicates (the two yearly sheets overlap), non-product codes such as postage and fees, "
            "and zero prices. Cancellations were kept separately to measure returns."
        ))
        st.write("")
        theme.card("Features", (
            "Per customer: recency, number of orders, total spend, average order value, tenure and "
            "share of spend returned. Skewed features are log-transformed, then all are standardised."
        ))
    with c2:
        theme.card("Method", (
            "K-Means, Gaussian Mixture and Ward agglomerative clustering were compared for 2–8 segments "
            "using silhouette, Davies-Bouldin and Calinski-Harabasz scores plus resampling stability. "
            "Segments are named automatically from their average behaviour."
        ))
        st.write("")
        theme.card("Limitations", (
            "Customers are mostly UK wholesalers, so segments may not transfer to retail consumers. "
            "Silhouette scores are moderate because buying behaviour is a continuum. The validation "
            "covers one six-month window, including the seasonal peak."
        ))

theme.footer("Customer Segmentation & Analytics · ML + AI Portfolio · tusharrkabadi1")
