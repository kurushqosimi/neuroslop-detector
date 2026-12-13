"""Exercise the actual CPU submission path twice, including CSV and JSONL parsing."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from common import documents, normalize, save_json
from evaluate import evaluate
from predict import infer

if __name__ == "__main__":
    records = {}
    for split in ["sample_input", "public"]:
        df = documents(f"data/{split}.jsonl")
        start = perf_counter()
        first = infer(df, "models/cpu_mean")
        elapsed = perf_counter() - start
        path = Path(f"runs/{split}_submission.csv")
        first.to_csv(path, index=False)
        second = infer(df, "models/cpu_mean")
        assert list(first.columns) == ["id", "score", "pred"]
        assert first.id.equals(df.id) and first.id.is_unique
        assert np.isfinite(first.score).all() and first.pred.isin([0, 1]).all()
        assert first.pred.equals(second.pred)
        diff = float((first.score - second.score).abs().max())
        assert diff <= 1e-3
        records[split] = dict(n=len(df), seconds=elapsed, max_delta=diff)
        print(split, records[split], flush=True)
        if split == "public":
            report = evaluate(documents("data/public.parquet"), pd.read_csv(path, dtype={"id": str}), n_boot=0)
            save_json("runs/fit_check_only.json", report)
    save_json("runs/repeatability.json", records)
