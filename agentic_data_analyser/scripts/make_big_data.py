"""Write a large synthetic sales CSV for the scale benchmark.

Run:  python scripts/make_big_data.py --rows 5000000      (writes data/big_sales.csv, ~400 MB)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "data" / "big_sales.csv"

REGIONS = np.array(["North", "South", "East", "West"])
SEGMENTS = np.array(["Consumer", "Corporate", "Small Business"])
CATEGORIES = np.array(["Electronics", "Furniture", "Clothing", "Groceries", "Toys"])
PRODUCTS = {
    "Electronics": (["Laptop", "Smartphone", "Headphones", "Monitor"], [850.0, 620.0, 120.0, 260.0]),
    "Furniture": (["Office Chair", "Desk", "Bookshelf"], [180.0, 340.0, 150.0]),
    "Clothing": (["Jacket", "T-Shirt", "Shoes"], [95.0, 22.0, 75.0]),
    "Groceries": (["Coffee Beans", "Olive Oil", "Tea Box"], [18.0, 12.0, 9.0]),
    "Toys": (["Puzzle", "Board Game", "Building Blocks"], [25.0, 40.0, 55.0]),
}


def build(rows: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    order_date = days[rng.integers(0, len(days), rows)]
    cat_idx = rng.choice(len(CATEGORIES), rows, p=[0.30, 0.15, 0.20, 0.25, 0.10])
    category = CATEGORIES[cat_idx]
    product = np.empty(rows, dtype=object)
    base_price = np.empty(rows, dtype="float64")
    for i, cat in enumerate(CATEGORIES):
        mask = cat_idx == i
        names, prices = PRODUCTS[cat]
        pick = rng.integers(0, len(names), mask.sum())
        product[mask] = np.array(names, dtype=object)[pick]
        base_price[mask] = np.array(prices)[pick]
    units = rng.integers(1, 6, rows)
    unit_price = np.round(base_price * rng.uniform(0.9, 1.1, rows), 2)
    discount = np.round(rng.choice([0.0, 0.05, 0.1, 0.15], rows, p=[0.55, 0.2, 0.15, 0.1]), 2)
    revenue = np.round(units * unit_price * (1 - discount), 2)
    return pd.DataFrame(
        {
            "order_id": np.arange(1, rows + 1),
            "order_date": order_date.strftime("%Y-%m-%d"),
            "region": REGIONS[rng.integers(0, 4, rows)],
            "product_category": category,
            "product": product,
            "customer_segment": SEGMENTS[rng.integers(0, 3, rows)],
            "units": units,
            "unit_price": unit_price,
            "discount": discount,
            "revenue": revenue,
        }
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=5_000_000)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    started = time.perf_counter()
    df = build(args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.csv as pacsv

        pacsv.write_csv(pa.Table.from_pandas(df, preserve_index=False), args.out)
    except ImportError:
        df.to_csv(args.out, index=False)
    size = args.out.stat().st_size / 1_048_576
    print(f"Wrote {args.rows:,} rows to {args.out} ({size:,.0f} MB) in {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
