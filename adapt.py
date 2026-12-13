"""Re-estimate prevalence using an in-domain, fixed-window detector."""
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from concurrent.futures import ProcessPoolExecutor
from common import SEED, documents, normalize, groups, partitions, save_json
from features import features

BASE = Path("data/controls")
SIZE = 400


def first(text):
    return " ".join(normalize(text).split())[:SIZE]


def train_controls():
    source = pd.read_parquet(BASE / "sources.parquet")
    jobs = pd.read_json(BASE / "jobs.jsonl", lines=True, dtype={"id": str, "source_id": str})
    answers = documents(BASE / "answers.jsonl")
    d = jobs[["id", "source_id"]].merge(answers, on="id")[["source_id", "text"]]
    df = source[source.domain == "calibration"].merge(d, left_on="id", right_on="source_id")
    for col in ("text_x", "text_y"):
        df[col] = df[col].map(first)
    df = df[(df.text_x != df.text_y) & (df.text_y.str.len() == SIZE) & (df.text_x.str.len() == SIZE)]
    pairs = pd.concat([df[["id", "lang"]].assign(text=df[col], label=i)
                       for i, col in enumerate(["text_x", "text_y"])], ignore_index=True)
    pairs["group_id"] = pairs.id
    _, fold = partitions(pairs)
    x = pd.DataFrame(map(features, pairs.text))
    prob = np.zeros(len(x))
    models = []
    for i in range(5):
        model = CatBoostClassifier(iterations=180, learning_rate=.055, depth=4, thread_count=3,
                                   random_seed=SEED, verbose=False, allow_writing_files=False)
        model.fit(x[fold != i], pairs.label[fold != i])
        prob[fold == i] = model.predict_proba(x[fold == i])[:, 1]
        models.append(model)
    pairs["score"], pairs["fold"] = prob, fold
    pairs.drop(columns="text").to_csv(BASE / "window_controls.csv", index=False)
    print(pairs.assign(pred=(prob >= .5)).groupby(["lang", "label"]).pred.agg(["mean", "size"]), flush=True)
    return models, set(source.id)


if __name__ == "__main__":
    models, exclude = train_controls()
    df = pd.read_parquet("data/crawl/sample.parquet")
    df["text"] = df.text.map(first)
    df = df[df.text.str.len().eq(SIZE) & ~df.id.isin(exclude)].reset_index(drop=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        x = pd.DataFrame(pool.map(features, df.text, chunksize=96))
    # Each document is evaluated by one model with the same training size as in calibration.
    fold = np.random.default_rng(SEED).integers(0, 5, size=len(x))
    score = np.zeros(len(df))
    for i, model in enumerate(models):
        score[fold == i] = model.predict_proba(x[fold == i])[:, 1]
    df["score"], df["fold"] = score, fold
    df["pred"] = (score >= .5).astype(int)
    print(df.groupby(["year", "lang"]).pred.agg(["mean", "size"]))
    df.drop(columns=["text", "url"]).to_csv("data/crawl/windows.csv.gz", index=False)
