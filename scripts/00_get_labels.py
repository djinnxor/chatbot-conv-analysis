"""Download the ORIGINAL public labels (evaluation only) via the Hugging Face datasets-server API.

The bank's file has only the 'conversation' column. The same 1,000 conversations are public as
NebulaByte/E-Commerce_Customer_Support_Conversations, with labels. This fetches all columns
(10 pages x 100 rows, no login needed) and saves data/labels/nebulabyte_train.parquet.
These labels are used ONLY for model selection (dev split) and evaluation (test split).
Run:  python scripts/00_get_labels.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://datasets-server.huggingface.co/rows"
DS = "NebulaByte/E-Commerce_Customer_Support_Conversations"


def main() -> None:
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        for attempt in range(5):
            r = requests.get(URL, params={"dataset": DS, "config": "default", "split": "train",
                                          "offset": offset, "length": 100}, timeout=60)
            if r.ok:
                break
            time.sleep(2 * (attempt + 1))
        r.raise_for_status()
        j = r.json()
        total = j["num_rows_total"]
        rows += [x["row"] for x in j["rows"]]
        offset += len(j["rows"])
        print(f"{offset}/{total}")
    df = pd.DataFrame(rows)
    out = ROOT / "data" / "labels" / "nebulabyte_train.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"saved {len(df)} rows, columns: {list(df.columns)} -> {out}")
    if len(df) != 1000:
        sys.exit("unexpected row count")


if __name__ == "__main__":
    main()
