"""Download the Olist CSVs from a pinned GitHub copy and verify their checksums.

    python -m store.download --out data

The original dataset is on Kaggle (login required): https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
(CC BY-NC-SA 4.0, by Olist). This script uses a public GitHub copy pinned to one commit, and checks every file
against its SHA-256 so a changed or truncated copy is never loaded.
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

MIRROR = ("https://raw.githubusercontent.com/ulrichtoussom/olist-ecommerce-sql-analysis/"
          "18d64fdeecbf2f09e500b7d0b7d768eeca3a4aeb/data/")
FILES = {
    "olist_orders_dataset.csv": "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
    "olist_order_items_dataset.csv": "0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279",
    "olist_order_payments_dataset.csv": "4f713964f2815dbbaa40b9488268c55aac3627bfce5aa96cf58d1f3616de3cc0",
    "olist_customers_dataset.csv": "983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2",
    "olist_products_dataset.csv": "3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc",
    "olist_sellers_dataset.csv": "1f643d2b950373b85735e7794b20986f528d7a000432e7c6f9bcbb44d0846a0e",
    "product_category_name_translation.csv": "a81f0d1f27b27e7293f761bc79e3ce8f348ee39c4b3ed3e49bde38f478586278",
}


def download(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = out / name
        if not (path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest):
            with urllib.request.urlopen(MIRROR + name, timeout=300) as r:
                path.write_bytes(r.read())
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != digest:
            raise SystemExit(f"{name}: checksum mismatch ({got}). Refusing to use it.")
        print(f"ok  {name}  {path.stat().st_size / 1e6:5.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    download(Path(ap.parse_args().out))
