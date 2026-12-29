import pandas as pd
from src.basket import basket_matrix, clean_uci
from src.generator import CATEGORY, generate
from src.recommenders import mine, recommend, similarity

DF = pd.DataFrame({"basket": [1, 1, 2, 2, 3],
                   "item": ["Paint", "Brush", "Paint", "Brush", "Wire"]})
M = basket_matrix(DF)


def test_basket_builder():
    assert M.shape == (3, 3) and M.loc[1, "Brush"]


def test_support_by_hand():
    freq = mine(M, support=.5)[0]
    pair = freq[freq["itemsets"] == frozenset({"Paint", "Brush"})]
    assert abs(pair["support"].iloc[0] - 2 / 3) < 1e-9


def test_excludes_basket_items():
    out = recommend(mine(M, support=.5, lift=1)[1], similarity(M), ["Paint"])
    assert [i for i, _ in out] == ["Brush"]


def test_seeded_and_large_enough():
    data = generate()
    assert data.equals(generate())
    assert data["basket"].nunique() >= 5000 and len(CATEGORY) >= 50


def test_uci_cleaning():
    raw = pd.DataFrame({"InvoiceNo": ["1", "C2"], "Description": ["a", "b"],
                        "Quantity": [1, 1], "Country": ["United Kingdom"] * 2})
    assert len(clean_uci(raw)[0]) == 1
