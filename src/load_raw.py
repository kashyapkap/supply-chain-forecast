"""Convert the UCI Online Retail II workbook (zip) into one Parquet file.

Usage: python load_raw.py <online_retail_ii.zip> <output.parquet>
"""
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import openpyxl
import pandas as pd


def read_sheet(args):
    zip_path, member, sheet = args
    with zipfile.ZipFile(zip_path) as z:
        book = openpyxl.load_workbook(io.BytesIO(z.read(member)), read_only=True, data_only=True)
    rows = book[sheet].iter_rows(values_only=True)
    header = [str(c).strip() for c in next(rows)]
    df = pd.DataFrame(rows, columns=header)
    df["source_sheet"] = sheet
    return df


def main(zip_path, out_path):
    with zipfile.ZipFile(zip_path) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".xlsx"))
        book = openpyxl.load_workbook(io.BytesIO(z.read(member)), read_only=True)
        sheets = book.sheetnames
    with ProcessPoolExecutor(max_workers=len(sheets)) as pool:
        parts = list(pool.map(read_sheet, [(zip_path, member, s) for s in sheets]))
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"Customer ID": "CustomerID"})
    for col in ("Invoice", "StockCode", "Description", "Country"):
        df[col] = df[col].astype("string").str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df.to_parquet(out_path)
    print(f"{len(df):,} rows from sheets {sheets} -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
