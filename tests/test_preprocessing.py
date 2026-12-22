import pandas as pd

from src.config import FEATURES
from src.preprocessing import build_customer_features, clean_transactions, features_from_inputs
from src.segments import action_for, name_segments


def make_raw():
    """Two customers plus the noise the cleaning must remove."""
    return pd.DataFrame({
        "Invoice": ["1001", "1001", "1002", "C1003", "1004", "1005", "1006", "1001"],
        "StockCode": ["85123A", "POST", "22423", "85123A", "21212", "21212", "84879", "85123A"],
        "Description": ["HEART", "POSTAGE", "CAKESTAND", "HEART", "CASES", "CASES", "BIRD", "HEART"],
        "Quantity": [10, 1, 2, 5, 4, 3, 1, 10],
        "InvoiceDate": pd.to_datetime([
            "2011-01-01", "2011-01-01", "2011-03-01", "2011-03-05",
            "2011-02-01", "2011-02-01", "2011-02-10", "2011-01-01",
        ]),
        "Price": [2.0, 15.0, 10.0, 2.0, 1.0, 1.0, 0.0, 2.0],
        "Customer ID": [1.0, 1.0, 1.0, 1.0, 2.0, None, 2.0, 1.0],
        "Country": ["United Kingdom"] * 8,
    })


def test_cleaning_removes_noise_and_splits_returns():
    sales, returns = clean_transactions(make_raw())
    # duplicate line, postage, missing customer and zero price are all dropped
    assert sorted(sales["invoice"].tolist()) == ["1001", "1002", "1004"]
    assert returns["invoice"].tolist() == []  # C1003 has positive quantity here, so not a return line


def test_returns_are_counted():
    raw = make_raw()
    raw.loc[3, "Quantity"] = -5
    _, returns = clean_transactions(raw)
    assert returns["invoice"].tolist() == ["C1003"]
    assert returns["return_value"].tolist() == [10.0]


def test_customer_features():
    raw = make_raw()
    raw.loc[3, "Quantity"] = -5
    sales, returns = clean_transactions(raw)
    customers = build_customer_features(sales, returns, "2011-03-11").set_index("customer_id")

    c1 = customers.loc[1]
    assert c1["frequency"] == 2                     # invoices 1001 and 1002
    assert c1["monetary"] == 40.0                   # 10*2 + 2*10
    assert c1["recency_days"] == 10                 # last purchase 1 March
    assert c1["tenure_days"] == 69                  # first purchase 1 January
    assert abs(c1["return_rate"] - 10 / 50) < 1e-9  # 10 returned of 50 bought


def test_features_ignore_data_after_snapshot():
    sales, returns = clean_transactions(make_raw())
    customers = build_customer_features(sales, returns, "2011-02-15").set_index("customer_id")
    assert customers.loc[1, "frequency"] == 1       # the March order is in the future


def test_features_from_inputs():
    row = features_from_inputs({
        "recency_days": 10, "frequency": 4, "monetary": 400,
        "tenure_days": 5, "return_rate": 1.5,
    })
    assert list(row.columns) == FEATURES
    assert row.loc[0, "avg_order_value"] == 100
    assert row.loc[0, "tenure_days"] == 10          # tenure can't be shorter than recency
    assert row.loc[0, "return_rate"] == 1.0         # clipped


def test_segment_names_are_unique_and_sensible():
    centroids = pd.DataFrame({
        "recency_days": [-0.8, 0.9, -0.6, 0.5, 0.1],
        "frequency": [1.2, -0.6, -0.5, -0.1, 0.3],
        "monetary": [1.1, -0.7, -0.3, -0.1, 0.4],
        "tenure_days": [0.7, 0.3, -1.4, 0.2, 0.1],
        "return_rate": [0.1, -0.5, -0.4, 1.9, 0.0],
    })
    names = name_segments(centroids)
    assert names[0] == "Champions"
    assert names[1] == "Lapsed Customers"
    assert names[2] == "New Customers"
    assert names[3] == "High-Return Customers"
    assert len(set(names.values())) == len(names)
    assert all(action_for(n) for n in names.values())
