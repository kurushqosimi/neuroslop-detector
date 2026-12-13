"""Small reproducible cluster sample from the two FineWeb repositories."""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
import json
import random

import pandas as pd

from common import SEED, save_json
from features import features

YEARS = range(2018, 2025)


def sample_file(job):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    name, lang, years, seed, revision = job
    rng = random.Random(seed)
    fs = HfFileSystem()
    rows = []
    with fs.open(name, "rb", revision=revision, block_size=2**20) as f:
        p = pq.ParquetFile(f)
        col = p.schema.names.index("dump")
        for year in years:
            options = []
            for j in range(p.num_row_groups):
                stats = p.metadata.row_group(j).column(col).statistics
                if stats and stats.has_min_max and all(f"-{year}-" in str(d) for d in (stats.min, stats.max)):
                    options.append(j)
            if not options and lang == "en" and f"-{year}-" in name:
                options = list(range(p.num_row_groups))
            if not options:
                continue
            j = rng.choice(options)
            df = p.read_row_group(j, columns=["text", "id", "url", "dump"]).to_pandas()
            df = df[df["dump"].str.contains(f"-{year}-")].sample(frac=1, random_state=seed).head(1000).copy()
            df["year"], df["lang"], df["cluster"] = year, lang, f"{name}#{j}"
            rows.append(df)
    print(lang, seed, [int(d.year.iloc[0]) for d in rows], flush=True)
    return rows


def collect(base, files):
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    ru, en = "HuggingFaceFW/fineweb-2", "HuggingFaceFW/fineweb"
    revisions = {ru: "af9c13333eb981300149d5ca60a8e9d659b276b9",
                 en: "9bb295ddab0e05d785b879661af7260fed5140fc"}
    save_json(base / "revisions.json", revisions)
    rus = sorted(f for f in fs.ls(f"datasets/{ru}/data/rus_Cyrl/train", detail=False) if f.endswith(".parquet"))
    dumps = sorted(fs.ls(f"datasets/{en}/data", detail=False))
    rng = random.Random(SEED)
    jobs = [(name, "ru", YEARS, 100+i, revisions[ru]) for i, name in enumerate(rng.sample(rus, files))]
    for year in YEARS:
        available = [d for d in dumps if f"-{year}-" in d]
        for j, dump in enumerate(rng.sample(available, min(files, len(available)))):
            paths = sorted(f for f in fs.ls(dump, detail=False) if f.endswith(".parquet"))
            jobs.append((rng.choice(paths), "en", [year], year*10+j, revisions[en]))
    with ThreadPoolExecutor(max_workers=5) as pool:
        parts = [d for result in pool.map(sample_file, jobs) for d in result]
    df = pd.concat(parts, ignore_index=True).drop_duplicates("id").drop_duplicates("text")
    df["domain"] = df.url.map(lambda s: (urlsplit(s).hostname or "").removeprefix("www."))
    print(pd.crosstab(df.year, df.lang), flush=True)
    df.to_parquet(base / "sample.parquet", index=False)


def classify(base, modeldir):
    from catboost import CatBoostClassifier
    df = pd.read_parquet(base / "sample.parquet")
    model = CatBoostClassifier()
    model.load_model(str(modeldir / "model.cbm"))
    cfg = json.loads((modeldir / "config.json").read_text())
    with ProcessPoolExecutor(max_workers=6) as pool:
        x = pd.DataFrame(pool.map(features, df.text, chunksize=64))
    df["score"] = model.predict_proba(x, thread_count=3)[:, 1]
    df["pred"] = (df.score >= cfg["threshold"]).astype(int)
    df.drop(columns=["text", "url"]).to_csv(base / "scores.csv.gz", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=4)
    ap.add_argument("--model", type=Path, default=Path("models/style"))
    ap.add_argument("--dir", type=Path, default=Path("data/crawl"))
    args = ap.parse_args()
    args.dir.mkdir(exist_ok=True, parents=True)
    if not (args.dir / "sample.parquet").exists():
        collect(args.dir, args.files)
    classify(args.dir, args.model)
