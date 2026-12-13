"""Teacher-forced token statistics, using only text and a fixed open language model."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from common import documents, normalize

BASE = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


def summarize(values):
    out = {}
    for j, name in enumerate(["nll", "entropy", "discrep", "logrank", "topprob", "gap"]):
        v = values[:, j]
        for k, stat in zip(["mean", "sd", "p10", "p50", "p90"], [v.mean(), v.std(), *np.quantile(v, [.1, .5, .9])]):
            out[name + "_" + k] = stat
        out[name + "_change"] = np.abs(np.diff(v)).mean() if len(v) > 1 else 0
        out[name + "_last"] = v[-min(40, len(v)):].mean()
        out[name + "_first"] = v[:40].mean()
    out["top1"] = np.mean(values[:, 3] == 0)
    out["top10"] = np.mean(values[:, 3] < np.log(10.5))
    out["outlier"] = np.mean(values[:, 0] > 8)
    out["certain"] = np.mean(values[:, 0] < .05)
    out["z"] = values[:, 2].mean() * np.sqrt(len(values))
    return out


@torch.inference_mode()
def extract(texts, base=BASE, batch=6, length=512, offline=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, revision=REVISION, local_files_only=offline, padding_side="right")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, revision=REVISION, dtype=dtype, local_files_only=offline).to(device).eval()
    encoded = []
    for t in texts:
        ids = tok.encode(normalize(t)[:5000], add_special_tokens=False, truncation=True, max_length=length)
        encoded.append([tok.eos_token_id] + (ids or [tok.eos_token_id]))
    order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
    rows = [None] * len(texts)
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        inputs = tok.pad([dict(input_ids=encoded[i]) for i in idx], return_tensors="pt", padding=True).to(device)
        x = inputs.input_ids
        logits = model(input_ids=x[:, :-1], use_cache=False).logits.flatten(0, 1)
        targets = x[:, 1:].reshape(-1, 1)
        stats = []
        for off in range(0, len(logits), 384):
            z = logits[off:off+384].float()
            obs = z.gather(1, targets[off:off+384])
            lp = z.log_softmax(1)
            p = lp.exp()
            nll = -lp.gather(1, targets[off:off+384]).squeeze(1)
            entropy = -(lp * p).sum(1)
            disp = ((lp.square() * p).sum(1) - entropy.square()).clamp_min(.01).sqrt()
            logrank = (z > obs).sum(1).float().log1p()
            top = z.amax(1)
            stats.append(torch.stack([nll, entropy, (entropy-nll)/disp, logrank, p.amax(1),
                                      top - obs.squeeze(1)], dim=1))
        data = torch.cat(stats).view(len(idx), -1, 6).cpu().numpy()
        del logits
        for i, v in zip(idx, data):
            rows[i] = summarize(v[:len(encoded[i])-1])
        if start % (batch*40) == 0:
            print(start, "/", len(texts), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/public.parquet")
    ap.add_argument("--output", default="runs/surprise/features.parquet")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()
    df = documents(args.data)
    feats = extract(df.text, batch=args.batch)
    feats.insert(0, "id", df.id)
    Path(args.output).parent.mkdir(exist_ok=True, parents=True)
    feats.to_parquet(args.output, index=False)
