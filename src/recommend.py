"""Usage: python src/recommend.py Paint Brush"""
import sys
from basket import basket_matrix
from generator import generate
from recommenders import mine, recommend, similarity

if __name__ == "__main__":
    items = sys.argv[1:]
    if not items:
        sys.exit(__doc__)
    matrix = basket_matrix(generate())
    unknown = set(items) - set(matrix.columns)
    if unknown:
        sys.exit(f"Unknown items: {', '.join(unknown)}")
    for item, why in recommend(mine(matrix)[1], similarity(matrix), items):
        print(f"{item:20} {why}")
