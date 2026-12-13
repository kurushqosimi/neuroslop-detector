"""Offline entry point. The model never sees URL, id, generator or labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from common import documents, normalize, predictions
from features import features


def infer(df, folder):
    folder = Path(folder)
    if folder.name in ("cpu_mean", "mean"):
        members = ["tfidf", "style"]
        if folder.name == "mean":
            members.append("encoder")
        scores = [infer(df, folder.parent / name).score.to_numpy() for name in members]
        return predictions(df.id, np.mean(scores, axis=0), .5)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    method = cfg["method"]
    if method in ("style", "surprise"):
        from catboost import CatBoostClassifier
        model = CatBoostClassifier()
        model.load_model(str(folder / "model.cbm"))
        x = pd.DataFrame(map(features, df.text))
        if method == "surprise":
            from surprise import extract
            x = pd.concat([x, extract(df.text, offline=True)], axis=1)
        score = model.predict_proba(x, thread_count=2)[:, 1]
    elif method == "tfidf":
        import joblib
        model = joblib.load(folder / "model.joblib")
        score = np.concatenate([model.predict_proba(df.text.iloc[i:i+128].map(normalize).str[:10000])[:, 1]
                                for i in range(0, len(df), 128)])
    elif method == "encoder":
        from encoder import predict_encoder
        score = predict_encoder(df.text, folder / "weights", cfg)
    else:
        raise ValueError(method)
    return predictions(df.id, score, cfg["threshold"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/mean")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    result = infer(documents(args.input), args.model)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
