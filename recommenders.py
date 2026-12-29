"""Popularity, rule and similarity recommenders, business rules, evaluation."""
import random
import time
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

ALGORITHMS = {"FP-Growth": fpgrowth, "Apriori": apriori}
RESTRICTED = {"Thinner"}  # flammable: never pushed


def mine(matrix, algorithm="FP-Growth", support=.02, confidence=.3, lift=1.5):
    """Return frequent itemsets and filtered rules."""
    freq = ALGORITHMS[algorithm](matrix, min_support=support, use_colnames=True)
    if freq.empty:
        return freq, pd.DataFrame()
    rules = association_rules(freq, metric="lift", min_threshold=lift)
    rules = rules[rules["confidence"] >= confidence]
    return freq, rules.sort_values(["confidence", "lift"], ascending=False)


def similarity(matrix):
    """Item-item cosine similarity on co-occurrence."""
    x = matrix.to_numpy(dtype=float)
    co = x.T @ x
    norm = np.sqrt(np.diag(co))
    sim = co / np.outer(norm, norm).clip(min=1e-9)
    np.fill_diagonal(sim, 0)
    return pd.DataFrame(sim, matrix.columns, matrix.columns)


def by_popularity(matrix, basket, k=5):
    order = matrix.sum().sort_values(ascending=False).index
    return [(i, "popular item") for i in order if i not in basket][:k]


def by_rules(rules, basket, k=5):
    found = {}
    for r in rules.itertuples():
        if r.antecedents <= set(basket):
            for item in sorted(r.consequents - set(basket)):
                found.setdefault(item, (
                    f"rule {', '.join(sorted(r.antecedents))}: "
                    f"confidence {r.confidence:.2f}, lift {r.lift:.2f}"))
    return list(found.items())[:k]


def by_similarity(sim, basket, k=5):
    known = [i for i in basket if i in sim.index]
    if not known:
        return []
    score = sim.loc[known].sum().drop(known)
    top = score[score > 0].nlargest(k)
    return [(i, f"similarity {s:.2f}") for i, s in top.items()]


def recommend(rules, sim, basket, month=None, k=5):
    """Rules first, then similarity, with business rules applied."""
    k = min(k, 5)
    blocked = set(RESTRICTED)
    if month in (7, 8):  # monsoon: no exterior painting push
        blocked |= {"Paint", "Primer"}
    out = {}
    for item, why in by_rules(rules, basket, 99) + by_similarity(sim, basket, 99):
        if item not in blocked and item not in basket:
            out.setdefault(item, why)
    return list(out.items())[:k]


def recovery_rate(freq, bundles):
    found = set(freq["itemsets"]) if not freq.empty else set()
    return sum(frozenset(b) in found for b, _ in bundles) / len(bundles)


def compare(matrix, supports=(.02, .03, .05)):
    """Apriori vs FP-Growth: run time, itemsets, rules."""
    rows = []
    for s in supports:
        for name in ALGORITHMS:
            start = time.perf_counter()
            freq, rules = mine(matrix, name, s)
            rows.append((name, s, round(time.perf_counter() - start, 3),
                         len(freq), len(rules)))
    return pd.DataFrame(rows, columns=[
        "algorithm", "min_support", "seconds (incl. rules)", "itemsets", "rules"])


def evaluate(df, seed=42):
    """Time split 80/20; hide one item from each test basket."""
    cut = df["date"].quantile(.8)
    train = df[df["date"] <= cut]
    matrix = pd.crosstab(train["basket"], train["item"]).gt(0)
    rules, sim = mine(matrix)[1], similarity(matrix)
    models = {
        "Popularity": lambda b: by_popularity(matrix, b),
        "Rules": lambda b: by_rules(rules, b),
        "Similarity": lambda b: by_similarity(sim, b),
    }
    rng = random.Random(seed)
    tests = []
    for items in df[df["date"] > cut].groupby("basket")["item"].apply(sorted):
        if len(items) > 1:
            hidden = rng.choice(items)
            tests.append((hidden, set(items) - {hidden}))
    rows = []
    for name, model in models.items():
        results = [(h, [i for i, _ in model(b)]) for h, b in tests]
        for k in (1, 3, 5):
            hit = sum(h in r[:k] for h, r in results) / len(results)
            shown = {i for _, r in results for i in r[:k]}
            rows.append((name, k, round(hit, 3), round(hit / k, 3),
                         round(len(shown) / matrix.shape[1], 3)))
    return pd.DataFrame(rows, columns=[
        "model", "k", "hit_rate", "precision", "coverage"])
