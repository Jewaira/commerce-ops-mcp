"""Load the Olist e-commerce CSVs into PostgreSQL.

Usage:
    python -m store.load_olist --data data/ --dsn postgresql://ops:ops@localhost:5432/store

Source: "Brazilian E-Commerce Public Dataset by Olist" (Kaggle, CC BY-NC-SA 4.0):
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
"""
import argparse
import io
import os
from pathlib import Path

import pandas as pd
import psycopg

SCHEMA = Path(__file__).with_name("schema.sql")
AS_OF = "2018-09-01"  # the data thins out after August 2018; questions are answered as of this date


def read(data: Path, name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(data / name, encoding="utf-8-sig", **kw)


def frames(data: Path) -> dict[str, pd.DataFrame]:
    cust = read(data, "olist_customers_dataset.csv", dtype=str)
    cust = cust.rename(columns={"customer_zip_code_prefix": "zip_prefix", "customer_city": "city",
                                "customer_state": "state"})

    sell = read(data, "olist_sellers_dataset.csv", dtype=str)
    sell = sell.rename(columns={"seller_zip_code_prefix": "zip_prefix", "seller_city": "city",
                                "seller_state": "state"})

    prod = read(data, "olist_products_dataset.csv")
    names = read(data, "product_category_name_translation.csv")
    prod = prod.merge(names, on="product_category_name", how="left")
    prod["category"] = prod["product_category_name_english"].fillna(prod["product_category_name"])
    prod["weight_g"] = prod["product_weight_g"].astype("Int64")
    prod = prod[["product_id", "category", "weight_g"]]

    orders = read(data, "olist_orders_dataset.csv")
    orders = orders.rename(columns={
        "order_status": "status", "order_purchase_timestamp": "purchased_at",
        "order_approved_at": "approved_at", "order_delivered_carrier_date": "handed_to_carrier",
        "order_delivered_customer_date": "delivered_at",
        "order_estimated_delivery_date": "estimated_delivery"})

    items = read(data, "olist_order_items_dataset.csv")
    items = items.rename(columns={"order_item_id": "item_no", "freight_value": "freight"})
    items = items[["order_id", "item_no", "product_id", "seller_id", "price", "freight"]]

    pay = read(data, "olist_order_payments_dataset.csv")
    pay = pay.rename(columns={"payment_sequential": "seq", "payment_type": "method",
                              "payment_installments": "installments", "payment_value": "amount"})

    return {"customers": cust, "sellers": sell, "products": prod, "orders": orders,
            "order_items": items, "payments": pay}


def copy(cur, table: str, df: pd.DataFrame) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    cols = ", ".join(df.columns)
    with cur.copy(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '\\N')") as cp:
        cp.write(buf.read())


def load(data: Path, dsn: str) -> dict[str, int]:
    dfs = frames(data)
    counts = {}
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(SCHEMA.read_text())
        for table, df in dfs.items():  # dict order respects foreign keys
            copy(cur, table, df)
            counts[table] = len(df)
        cur.execute("INSERT INTO store_meta VALUES ('as_of', %s)", (AS_OF,))
        cur.execute("ANALYZE")
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dsn", default=os.environ.get("STORE_DSN", "postgresql://ops:ops@localhost:5432/store"))
    a = ap.parse_args()
    for t, n in load(Path(a.data), a.dsn).items():
        print(f"{t:12s} {n:>8,}")
