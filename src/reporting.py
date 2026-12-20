"""Tiny helpers to write Markdown tables without extra dependencies."""
import numpy as np
import pandas as pd


def _fmt(v, nd):
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def md_table(df: pd.DataFrame, nd: int = 4, index: bool = False) -> str:
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(_fmt(v, nd) for v in row) + " |")
    return "\n".join(out)