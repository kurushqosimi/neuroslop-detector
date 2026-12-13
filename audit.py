"""Check the organizers' files, including a deliberately brittle negative control."""
from pathlib import Path
import hashlib
import pandas as pd

from common import documents, metrics, normalize, partitions, save_json


def audit():
    path = Path("data/public.parquet")
    df = documents(path)
    sample = documents("data/sample_input.jsonl")
    example = pd.read_csv("data/sample_predictions.csv", dtype={"id": str})
    if not df.text.str.len().eq(df.length).all():
        raise ValueError("Invalid length column")
    if set(sample.id) != set(example.id) or example.id.duplicated().any():
        raise ValueError("Invalid sample ids")
    groups, fold = partitions(df)
    result = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "n": len(df), "unique_texts": df.text.nunique(), "n_groups": len(set(groups)),
              "sample_exact_matches": len(df.merge(sample, on=["id", "text"])),
              "by_generator": pd.crosstab(df.generator, df.lang).to_dict(orient="index"),
              "length": df.groupby("label").length.agg(["min", "median", "max"]).to_dict(orient="index"),
              "folds": pd.crosstab(fold, df.label).to_dict(orient="index")}
    for name, text in [("raw", df.text), ("clean", df.text.map(normalize))]:
        leak = (~text.str.endswith("\n")).astype(int)
        result[name] = metrics(df.label, leak, leak)
    save_json("runs/audit.json", result)
    df[["id", "text"]].to_json("data/public.jsonl", orient="records", lines=True, force_ascii=False)
    print(result)


if __name__ == "__main__":
    audit()
