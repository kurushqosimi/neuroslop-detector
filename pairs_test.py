"""Evaluate pair-only models on the same unseen source groups and audit confounders."""
from pathlib import Path
import numpy as np
import pandas as pd
from common import documents, normalize, best_threshold, metrics, save_json
from train import fit, matrix
from threadpoolctl import threadpool_limits
from features import features
import re

if __name__ == "__main__":
    df = documents("data/pilot/pairs.parquet")
    assert df.groupby("group_id").split.nunique().max() == 1
    assert df.groupby("source_id").label.sum().eq(1).all()
    assert df.text.map(normalize).nunique() == len(df)
    tr, val, test = [df.split == s for s in ["train", "val", "test"]]
    report = {"split_sizes": df.split.value_counts().to_dict()}
    for method in ["tfidf", "style", "confounds"]:
        if method == "confounds":
            x = pd.DataFrame(dict(ru=df.lang.eq("ru").astype(int), length=df.length,
                                  markdown=df.text.str.count(r"(?m)^#|[*][*]"),
                                  bullet=df.text.str.count(r"(?m)^\s*[-*] ")))
        else:
            x = matrix(df, method)
        with threadpool_limits(limits=2):
            model = fit(x[tr], df.label[tr], method)
            threshold = best_threshold(df.label[val], model.predict_proba(x[val])[:, 1])
            score = model.predict_proba(x[test])[:, 1]
        report[method] = metrics(df.label[test], score, score >= threshold)
    def plain(text):
        return " ".join(re.sub(r"[#*_>|~]", " ", text).split())[:400]

    plain_text = df.text.map(plain)
    complete = plain_text.str.len().eq(400).groupby(df.source_id).transform("all")
    x = pd.DataFrame(map(features, plain_text))
    tr, val, test = tr & complete, val & complete, test & complete
    model = fit(x[tr], df.label[tr], "style")
    threshold = best_threshold(df.label[val], model.predict_proba(x[val])[:, 1])
    score = model.predict_proba(x[test])[:, 1]
    report["plain_400"] = metrics(df.label[test], score, score >= threshold)
    report["n_pairs_400"] = int(complete.sum() // 2)
    print(report)
    save_json("runs/pairs.json", report)
