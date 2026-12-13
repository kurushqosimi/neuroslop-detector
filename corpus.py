"""Create balanced RU/EN requests and validate offline model responses."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import pandas as pd

from common import SEED, documents, normalize, partitions, save_json

TASKS = {
    "rewrite": ("Перепиши своими словами, сохрани факты, объём и форматирование.",
                "Rewrite in your own words, preserving facts, length and formatting."),
    "title": ("Напиши веб-страницу по этому заголовку.", "Write a web page from this title."),
    "continue": ("Продолжи текст. Выведи только продолжение.", "Continue this text. Return only the continuation."),
    "summary": ("Перескажи текст примерно вдвое короче.", "Retell this text in about half the length."),
}


def key(text):
    return hashlib.sha256(re.sub(r"[\W_]+", "", text.casefold()).encode()).hexdigest()


def request(row, task, generator):
    t = normalize(row.text)
    ru = row.lang == "ru"
    prefix = t[:len(t) // 4].rsplit(" ", 1)[0] if task == "continue" else ""
    if task == "title":
        source = t.splitlines()[0].lstrip("# ")[:150]
    else:
        source = prefix or t
    goal = len(t) // 2 if task == "summary" else len(t) - len(prefix)
    instruction = TASKS[task][0 if ru else 1]
    end = (f"Пиши по-русски, около {goal} знаков. Верни только текст без пояснений."
           if ru else f"Write in English, about {goal} characters. Return only the text without commentary.")
    prompt = f"{instruction} {end}\n\n<document>\n{source}\n</document>"
    uid = hashlib.sha256(f"{row.id}|{task}|{generator}|{prompt}".encode()).hexdigest()[:24]
    return dict(id=uid, source_id=row.id, group_id=str(row.group_id), generator=generator, lang=row.lang,
                task=task, prompt=prompt, prefix=prefix, split=row.split)


def prepare(df, n, generators):
    if len(set(generators)) != len(generators):
        raise ValueError("Generator names must be distinct")
    df = df.copy()
    group, folds = partitions(df)
    df["group_id"] = [f"source-{i}" for i in group]
    df["split"] = ["test" if i == 0 else "val" if i == 1 else "train" for i in folds]
    eligible = df[(df.label == 0) & df.text.str.len().between(700, 4500)].copy()
    eligible["text"] = eligible.text.map(normalize)
    eligible = eligible.drop_duplicates("group_id")
    requests, originals = [], []
    for lang in ("ru", "en"):
        subset = eligible[eligible.lang == lang].sample(n=n, random_state=SEED)
        originals.append(subset)
        for i, row in enumerate(subset.itertuples(index=False)):
            task = list(TASKS)[i % len(TASKS)]
            generator = generators[(i // len(TASKS)) % len(generators)]
            requests.append(request(row, task, generator))
    return pd.concat(originals, ignore_index=True), pd.DataFrame(requests)


def assemble(originals, jobs, answers):
    if answers.id.duplicated().any() or set(jobs.id) != set(answers.id):
        raise ValueError("Exactly one response per job is required")
    table = jobs.merge(answers[["id", "text"]], on="id", validate="one_to_one")
    table["text"] = [normalize(p + " " + t) for p, t in zip(table.prefix, table.text)]
    table["label"] = 1
    originals = originals.copy()
    originals["source_id"] = originals.id
    originals["task"] = "original"
    seen = set(originals.text.map(key))
    kept = []
    for row in table.itertuples():
        digest = key(row.text)
        if digest in seen or len(row.text) < 200 or len(row.text) > 8000:
            continue
        seen.add(digest)
        kept.append(row.id)
    table = table[table.id.isin(kept)]
    originals = originals[originals.id.isin(table.source_id)]
    if not len(table):
        raise ValueError("All pairs rejected")
    table = table.merge(originals[["source_id", "url"]], on="source_id", validate="one_to_one")
    cols = ["id", "source_id", "group_id", "text", "label", "lang", "generator", "task", "split", "url"]
    pairs = pd.concat([originals[cols], table[cols]], ignore_index=True)
    pairs["length"] = pairs.text.str.len()
    return pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "assemble"])
    ap.add_argument("--data", default="data/public.parquet")
    ap.add_argument("--dir", type=Path, default=Path("data/pilot"))
    ap.add_argument("--per-lang", type=int, default=48)
    ap.add_argument("--generators", nargs="+", default=["Qwen/Qwen2.5-7B-Instruct",
                    "mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen3-8B"])
    args = ap.parse_args()
    base = args.dir
    base.mkdir(exist_ok=True, parents=True)
    if args.command == "prepare":
        original, jobs = prepare(documents(args.data), args.per_lang, args.generators)
        original.to_parquet(base / "originals.parquet", index=False)
        jobs.to_json(base / "jobs.jsonl", orient="records", lines=True, force_ascii=False)
        print(pd.crosstab(jobs.generator, [jobs.lang, jobs.task]))
    else:
        jobs = pd.read_json(base / "jobs.jsonl", lines=True, dtype={"id": str, "source_id": str})
        pairs = assemble(documents(base / "originals.parquet"), jobs, documents(base / "answers.jsonl"))
        pairs.to_parquet(base / "pairs.parquet", index=False)
        stats = pairs.assign(markdown=pairs.text.str.contains(r"(?m)^#|[*][*]"),
                             lists=pairs.text.str.contains(r"(?m)^\s*[-*] "))
        stats.groupby(["label", "lang", "task"]).agg(n=("id", "size"), median=("length", "median"),
              markdown=("markdown", "mean"), lists=("lists", "mean")).to_csv(base / "confounds.csv")
        save_json(base / "stats.json", {"requested": len(jobs), "accepted": len(pairs) // 2,
                                      "models": sorted(jobs.generator.unique())})
