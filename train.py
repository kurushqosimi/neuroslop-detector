"""Group cross-validation, generator holdouts and final CPU fit."""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from common import SEED, best_threshold, documents, metrics, normalize, partitions, predictions, save_json, slices
from features import features


def matrix(df, method):
    if method == "tfidf":
        return df.text.map(normalize).str[:10000]
    digest = hashlib.sha256(Path("features.py").read_bytes() + Path("common.py").read_bytes())
    for text in df.text:
        digest.update(hashlib.sha256(text.encode()).digest())
    path = Path("cache") / (digest.hexdigest() + ".parquet")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame(map(features, df.text)).to_parquet(path, index=False)
    style = pd.read_parquet(path)
    if method == "surprise":
        extra = pd.read_parquet("runs/surprise/features.parquet").set_index("id").loc[df.id]
        if not np.isfinite(extra.values).all():
            raise ValueError("Invalid token statistics")
        style = pd.concat([style, extra.reset_index(drop=True)], axis=1)
    return style


def fit(x, y, method):
    if method == "tfidf":
        model = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000,
                            sublinear_tf=True, min_df=3),
            LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))
    else:
        model = CatBoostClassifier(iterations=350, depth=6, learning_rate=.075, verbose=False,
                                   random_seed=SEED, thread_count=3, allow_writing_files=False)
    return model.fit(x, y)


def experiment(df, method, logo=False):
    out = Path("runs") / method
    out.mkdir(parents=True, exist_ok=True)
    group, fold = partitions(df)
    pd.DataFrame(dict(id=df.id, group=group, fold=fold)).to_csv(out / "folds.csv", index=False)
    x = matrix(df, method)
    y = df.label.to_numpy()

    def crossfit(exclude=None):
        scores = np.full(len(df), np.nan)
        pred = np.zeros(len(df), dtype=int)
        target = np.ones(len(df), dtype=bool)
        allowed = target
        if exclude is not None:
            held = df.generator.eq(exclude).to_numpy()
            target = (y == 0) | held
            allowed = ~np.isin(group, group[held])
        for i in range(5):
            test = (fold == i) & target
            val = (fold == (i + 1) % 5) & allowed
            train = (fold != i) & ~val & allowed
            model = fit(x[train], y[train], method)
            threshold = best_threshold(y[val], model.predict_proba(x[val])[:, 1])
            scores[test] = model.predict_proba(x[test])[:, 1]
            pred[test] = scores[test] >= threshold
            print(method, exclude or "OOF", i, int(train.sum()), int(test.sum()), flush=True)
        result = predictions(df.id[target], scores[target], .5)
        result["pred"] = pred[target]
        return result

    p = crossfit()
    p.to_csv(out / "oof.csv", index=False)
    report = slices(df, p)
    save_json(out / "metrics.json", report)
    print({k: v for k, v in report.items() if not isinstance(v, dict)}, flush=True)
    threshold = best_threshold(y, p.score)
    model = fit(x, y, method)
    folder = Path("models") / method
    folder.mkdir(parents=True, exist_ok=True)
    if method in ("style", "surprise"):
        model.save_model(str(folder / "model.cbm"))
        imp = pd.Series(model.feature_importances_, index=x.columns).sort_values(ascending=False)
        imp.to_csv(out / "importance.csv", header=["importance"])
    else:
        joblib.dump(model, folder / "model.joblib", compress=3)
    save_json(folder / "config.json", dict(method=method, threshold=threshold))
    if logo:
        summary = {}
        for j, generator in enumerate(sorted(df.loc[df.label == 1, "generator"].unique())):
            test = crossfit(generator)
            test.to_csv(out / f"logo_{j}.csv", index=False)
            summary[generator] = metrics(df.set_index("id").loc[test.id, "label"], test.score, test.pred)
            save_json(out / "logo.json", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/public.parquet")
    ap.add_argument("--method", choices=["style", "tfidf", "surprise"], default="style")
    ap.add_argument("--logo", action="store_true")
    args = ap.parse_args()
    with threadpool_limits(limits=2):
        experiment(documents(args.data), args.method, args.logo)
