"""Basket matrix builder and UCI Online Retail cleaning."""
import pandas as pd


def basket_matrix(df, basket="basket", item="item"):
    """One-hot (True/False) basket x item matrix."""
    return pd.crosstab(df[basket], df[item]).gt(0)


def clean_uci(df, country="United Kingdom"):
    """Clean UCI data; return (data, rows removed at each step)."""
    log = {}
    steps = [
        ("cancelled", lambda d: ~d["InvoiceNo"].astype(str).str.startswith("C")),
        ("no description", lambda d: d["Description"].notna()),
        ("quantity <= 0", lambda d: d["Quantity"] > 0),
        ("other countries", lambda d: d["Country"] == country),
    ]
    for name, keep in steps:
        before = len(df)
        df = df[keep(df)]
        log[name] = before - len(df)
    return df, log
