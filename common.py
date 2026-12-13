"""Data contracts and evaluation shared by CPU and GPU experiments."""
from pathlib import Path
import json
import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42


def normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def documents(path):
    if str(path).endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        with open(path, encoding="utf-8-sig") as src:
            df = pd.DataFrame([json.loads(line) for line in src if line.strip()])
    for col in ("id", "text"):
        if col not in df or not df[col].map(lambda x: isinstance(x, str)).all():
            raise ValueError(f"{col} must contain strings")
    if df.id.duplicated().any() or df.empty:
        raise ValueError("Expected distinct ids and nonempty input")
    return df.reset_index(drop=True)


def groups(df):
    """Union source ids, hosts and normalized text matches, including transitive links."""
    parent = list(range(len(df)))
    seen = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(df.itertuples(index=False)):
        host = urlsplit(str(getattr(row, "url", ""))).hostname or ""
        content = re.sub(r"[\W_]+", "", row.text.casefold())
        for field, key in [("host", host.removeprefix("www.")), ("text", content),
                           ("group", getattr(row, "group_id", None))]:
            if pd.notna(key) and key:
                parent[root(i)] = root(seen.setdefault((field, key), i))
    return np.array([root(i) for i in range(len(df))])


def partitions(df, k=5):
    group = groups(df)
    fold = np.full(len(df), -1)
    splitter = StratifiedGroupKFold(k, shuffle=True, random_state=SEED)
    for i, (_, test) in enumerate(splitter.split(df, df.label, group)):
        fold[test] = i
    return group, fold


def best_threshold(y, scores):
    p, r, thresholds = precision_recall_curve(y, scores)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(thresholds[np.argmax(f[:-1])])


def metrics(y, score, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Metrics require both labels")
    fp, tp, _ = roc_curve(y, score)
    return dict(n=len(y), n_llm=int(sum(y)), pr_auc=float(average_precision_score(y, score)),
                roc_auc=float(roc_auc_score(y, score)), tpr_at_fpr_1pct=float(tp[fp <= .01].max()),
                f1=float(f1_score(y, pred)), fpr=float(pred[y == 0].mean()), tpr=float(pred[y == 1].mean()))


def predictions(ids, score, threshold):
    values = np.asarray(score, dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(threshold):
        raise ValueError("Non-finite score or threshold")
    return pd.DataFrame({"id": list(ids), "score": values, "pred": (values >= threshold).astype(int)})


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def slices(df, preds):
    if set(preds.id) != set(df.id) or preds.id.duplicated().any():
        raise ValueError("Prediction ids must match the input exactly")
    if not preds.pred.isin([0, 1]).all() or not np.isfinite(preds.score).all():
        raise ValueError("Invalid prediction")
    d = df.merge(preds, on="id", validate="one_to_one")
    d["len_bin"] = pd.cut(d.length, [0, 1000, 3000, 8000, np.inf], right=False,
                          labels=["<1k", "1k-3k", "3k-8k", ">=8k"])

    def report(part):
        return metrics(part.label, part.score, part.pred)

    result = report(d)
    for col in ("lang", "len_bin", "generator"):
        out = {}
        for key, part in d.groupby(col, observed=True):
            if col == "generator" and part.label.sum():
                part = pd.concat([d[d.label == 0], part[part.label == 1]])
            if part.label.nunique() == 2:
                out[str(key)] = report(part)
        result["by_" + col] = out
    result["worst_generator_roc_auc"] = min(v["roc_auc"] for v in result["by_generator"].values())
    return result
