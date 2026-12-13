"""Independent controls for domain shift, calibration and paraphrasing."""
from pathlib import Path
import numpy as np
import pandas as pd
import re
from common import SEED, documents, normalize, partitions, save_json
from corpus import request
from predict import infer

MODEL = "Qwen/Qwen2.5-3B-Instruct"
BASE = Path("data/controls")


def nonweb():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    stack = "datasets/sentence-transformers/stackexchange-duplicates/body-body-pair/train-00000-of-00001.parquet"
    with fs.open(stack, "rb", revision="1c9657aec12d9e101667bb9593efcc623c4a68ff") as src:
        qa = next(pq.ParquetFile(src).iter_batches(batch_size=12000, columns=["body1"])).to_pandas().body1
    with fs.open("datasets/CShorten/ML-ArXiv-Papers/ML-Arxiv-Papers.csv", "rb",
                 revision="c878972daa0a5ec5f0d684354b6c8018f27d1316") as src:
        science = pd.read_csv(src, nrows=12000).abstract
    coding = qa.str.contains(r"<code>|[{};]|def \w+\(|\b(?:import|function|return|class)\s+\w+", na=False)
    rows = []
    for label, series in [("qa", qa[~coding]), ("code", qa[coding]), ("science", science)]:
        options = series.dropna().drop_duplicates()
        options = options[options.str.len().between(450, 1300)]
        for idx, text in options.sample(n=min(24, len(options)), random_state=SEED).items():
            rows.append(dict(id=f"{label}-{idx}", text=normalize(text), domain=label, lang="en", label=0))
    return pd.DataFrame(rows)


def prepare():
    BASE.mkdir(parents=True, exist_ok=True)
    public = documents("data/public.parquet")
    _, fold = partitions(public)
    eligible = public[(fold == 0) & public.lang.isin(["ru", "en"]) & public.length.between(500, 1400)]
    stress = eligible.groupby(["lang", "label"], group_keys=False).sample(n=16, random_state=SEED).copy()
    stress["domain"] = np.where(stress.label == 1, "paraphrase", "edit")
    crawl = pd.read_parquet("data/crawl/sample.parquet")
    crawl = crawl[(crawl.year == 2020) & crawl.text.str.len().between(600, 1350)]
    calibration = crawl.groupby("lang", group_keys=False).sample(n=96, random_state=SEED).copy()
    calibration["domain"] = "calibration"
    calibration["label"] = 0
    cols = ["id", "text", "domain", "lang", "label"]
    df = pd.concat([calibration[cols], stress[cols], nonweb()[cols]], ignore_index=True)
    df["group_id"] = df.id
    df["split"] = "control"
    df.to_parquet(BASE / "sources.parquet", index=False)
    jobs = []
    for row in df.itertuples():
        job = request(row, "rewrite", MODEL)
        if row.domain == "edit":
            instruction = ("Исправь только опечатки и грамматику. Верни только исправленный текст."
                           if row.lang == "ru" else "Only fix spelling and grammar. Return only the corrected text.")
            job["prompt"] = instruction + "\n" + row.text
        jobs.append(job)
    pd.DataFrame(jobs).to_json(BASE / "jobs.jsonl", orient="records", lines=True, force_ascii=False)
    print(df.groupby(["domain", "lang"]).size())


def evaluate(model_dir="models/style"):
    from train import fit, matrix
    jobs = pd.read_json(BASE / "jobs.jsonl", lines=True, dtype={"id": str, "source_id": str})
    responses = documents(BASE / "answers.jsonl")
    sources = pd.read_parquet(BASE / "sources.parquet")
    d = jobs[["id", "source_id"]].merge(responses, on="id", validate="one_to_one")
    d = sources.merge(d.rename(columns={"text": "variant", "id": "job_id"}),
                      left_on="id", right_on="source_id", validate="one_to_one")
    if len(d) != len(sources):
        raise ValueError("Missing controls")
    d["variant"] = d.variant.map(normalize)
    d["copy"] = d.variant.eq(d.text.map(normalize))
    d["keep"] = (d.variant.str.len() / d.text.str.len()).between(.45, 1.8) & (~d["copy"] | d.domain.eq("edit"))
    public = documents("data/public.parquet")
    _, fold = partitions(public)
    x = matrix(public, "style")
    train = fold >= 2
    model = fit(x[train], public.label[train], "style")
    from features import features
    from common import best_threshold
    threshold = best_threshold(public.label[fold == 1], model.predict_proba(x[fold == 1])[:, 1])
    for name in ("text", "variant"):
        part = d[["id", name]].rename(columns={name: "text"})
        d[name + "_score"] = infer(part, model_dir).score
        d[name + "_held"] = model.predict_proba(pd.DataFrame(map(features, part.text)))[:, 1]
        d[name + "_pred"] = (d[name + "_held"] >= threshold).astype(int)
    d.drop(columns=["text", "variant"]).to_csv(BASE / "controls.csv", index=False)
    print(d[d.keep].groupby(["domain", "lang"])[["text_pred", "variant_pred"]].agg(["mean", "size"]))
    save_json(BASE / "details.json", {"threshold": threshold, "model": MODEL, "n": len(d)})


if __name__ == "__main__":
    import sys
    (prepare if sys.argv[1] == "prepare" else evaluate)()
