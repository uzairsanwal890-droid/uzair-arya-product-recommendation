"""Seeded synthetic data for a hardware store (Scenario 9)."""
import random
from pathlib import Path
import pandas as pd

CATEGORIES = {
    "Paint": "Paint,Brush,Roller,Masking Tape,Primer,Putty,Thinner,Paint Tray,Sandpaper,Putty Knife,Enamel,Varnish",
    "Plumbing": "PVC Pipe,Elbow Joint,Solvent Cement,Water Tap,Teflon Tape,Valve,Tee Joint,Shower,Flex Hose,Sink Waste,Pipe Clamp",
    "Electrical": "Wire,Switch,Socket,Insulation Tape,LED Bulb,Holder,Breaker,Extension Board,Fan Regulator,Switch Board,Tester",
    "Woodwork": "Plywood,Screws,Wood Glue,Nails,Hinges,Door Handle,Lock,Wood Saw,Drawer Slide,Chisel,Measuring Tape",
    "Masonry": "Cement,Trowel,Bucket,Tile Adhesive,Tile Grout,Spirit Level,Shovel,Wire Mesh,Gloves,Safety Goggles,Hammer",
}
BUNDLES = [  # (items, probability)
    (["Paint", "Brush", "Roller", "Masking Tape"], .18),
    (["PVC Pipe", "Elbow Joint", "Solvent Cement"], .14),
    (["Wire", "Switch", "Socket", "Insulation Tape"], .14),
    (["Plywood", "Screws", "Wood Glue"], .10),
    (["Cement", "Trowel", "Bucket"], .08),
]
CATEGORY = {p: c for c, names in CATEGORIES.items() for p in names.split(",")}


def catalogue():
    """Product id, name, category and sample price (PKR)."""
    rng = random.Random(7)
    return pd.DataFrame(
        [(f"P{i:03}", p, c, rng.randrange(50, 3000, 10))
         for i, (p, c) in enumerate(CATEGORY.items(), 1)],
        columns=["product_id", "name", "category", "price"])


def generate(n=6000, seed=42):
    """One row per (basket, item), over eight months of 2026."""
    rng = random.Random(seed)
    days = sorted(rng.choices(range(243), k=n))
    rows = []
    for basket_id, day in enumerate(days):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(
            days=day, hours=rng.randint(9, 20))
        basket = set(rng.sample(list(CATEGORY), rng.randint(1, 3)))
        for items, prob in BUNDLES:
            if rng.random() < prob:
                basket.update(items)
        customer = rng.randint(1, 300)
        rows += [(basket_id, customer, date, i) for i in sorted(basket)]
    return pd.DataFrame(rows, columns=["basket", "customer", "date", "item"])


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    generate().head(500).to_csv(out / "sample_transactions.csv", index=False)
    catalogue().to_csv(out / "catalogue.csv", index=False)
