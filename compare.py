"""Official metrics on aligned out-of-fold predictions. No fitted-on-public scores."""
from pathlib import Path
import numpy as np
import pandas as pd
from common import documents, predictions, save_json, slices
from evaluate import evaluate

METRICS = ["pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1", "fpr", "tpr", "worst_generator_roc_auc"]


def compare():
    df = documents("data/public.parquet")
    tables = []
    summaries = []
    results = {}
    for method in ["tfidf", "style", "encoder", "judge", "surprise"]:
        path = Path("runs") / method / "oof.csv"
        if not path.exists():
            print("Not yet available:", method)
            continue
        p = pd.read_csv(path, dtype={"id": str})
        slices(df, p)
        results[method] = p.set_index("id").loc[df.id].score.values
    if "style" in results and "tfidf" in results:
        results["cpu_mean"] = (results["style"] + results["tfidf"]) / 2
    if "encoder" in results and "cpu_mean" in results:
        results["mean"] = (2 * results["cpu_mean"] + results["encoder"]) / 3
    for method, score in results.items():
        path = Path("runs") / method
        if method in ("mean", "cpu_mean"):
            path.mkdir(exist_ok=True, parents=True)
            p = predictions(df.id, score, .5)
            p.to_csv(path / "oof.csv", index=False)
        else:
            p = pd.read_csv(path / "oof.csv", dtype={"id": str})
        report = evaluate(df, p, n_boot=0)
        save_json(path / "evaluation.json", report)
        tables.append(dict(method=method, **{k: report[k] for k in METRICS}))
        for group in ["by_generator", "by_lang", "by_length"]:
            for name, row in report[group].items():
                summaries.append(dict(method=method, group=group, name=name, **row))
        if method in ("surprise", "style"):
            joined = df.merge(p, on="id")
            wrong = joined[joined.pred != joined.label]
            worst = pd.concat([wrong[wrong.label == 0].nlargest(12, "score"),
                               wrong[wrong.label == 1].nsmallest(12, "score")])
            worst.drop(columns=["text", "url"]).to_csv(path / "errors.csv", index=False)
    table = pd.DataFrame(tables).set_index("method")
    table.to_csv("runs/comparison.csv")
    pd.DataFrame(summaries).to_csv("runs/slices.csv", index=False)
    print(table.round(4).to_string())


if __name__ == "__main__":
    compare()
