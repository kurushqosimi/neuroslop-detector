"""Fine-tune a multilingual transformer, without external services at prediction."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from common import SEED, best_threshold, documents, normalize, partitions, predictions, save_json, slices

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def encode(texts, tokenizer, length):
    tokenized = []
    for text in texts:
        text = normalize(text)
        if len(text) > 6000:
            text = text[:3000] + "\n" + text[-3000:]
        ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        limit = length - tokenizer.num_special_tokens_to_add(pair=False)
        if len(ids) > limit:
            ids = ids[:limit - limit // 3] + ids[-(limit // 3):]
        tokenized.append({"input_ids": tokenizer.build_inputs_with_special_tokens(ids)})
    return tokenized


def batches(indices, tokens, tok, size):
    for start in range(0, len(indices), size):
        idx = indices[start:start+size]
        batch = tok.pad([tokens[i] for i in idx], padding=True, pad_to_multiple_of=8,
                        return_tensors="pt", return_attention_mask=True)
        yield idx, batch.to(DEVICE)


@torch.inference_mode()
def score(model, tok, tokens, idx, size):
    model.eval()
    out = []
    for _, batch in batches(idx, tokens, tok, size):
        out.extend(model(**batch).logits.float().softmax(-1)[:, 1].cpu().tolist())
    return np.array(out)


def predict_encoder(texts, path, config):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(DEVICE)
    tokens = encode(texts, tok, config["length"])
    return score(model, tok, tokens, np.arange(len(tokens)), config["batch"])


def train(model_name, tok, tokens, labels, indices, cfg):
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.01)
    rng = np.random.default_rng(SEED)
    use_bf16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(cfg["epochs"]):
        model.train()
        losses = []
        for idx, batch in batches(rng.permutation(indices), tokens, tok, cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**batch, labels=torch.as_tensor(labels[idx], dtype=torch.long, device=DEVICE)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            losses.append(loss.item())
        print("epoch", epoch, "train loss", np.mean(losses), flush=True)
    return model


def run(args):
    df = documents(args.data)
    _, fold = partitions(df)
    tok = AutoTokenizer.from_pretrained(args.base)
    tokens = encode(df.text, tok, args.length)
    y = df.label.to_numpy()
    cfg = dict(method="encoder", length=args.length, batch=args.batch, lr=args.lr,
               epochs=args.epochs, base=args.base)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    parts = []
    for i in range(5):
        val = np.where(fold == (i+1) % 5)[0]
        test = np.where(fold == i)[0]
        tr = np.where((fold != i) & (fold != (i+1) % 5))[0]
        model = train(args.base, tok, tokens, y, tr, cfg)
        threshold = best_threshold(y[val], score(model, tok, tokens, val, args.batch))
        p = predictions(df.id.iloc[test], score(model, tok, tokens, test, args.batch), threshold)
        parts.append(p)
        p.to_csv(out / f"fold_{i}.csv", index=False)
        print(i, "AP", slices(df.iloc[test], p)["pr_auc"], flush=True)
        del model
    p = pd.concat(parts, ignore_index=True)
    p.to_csv(out / "oof.csv", index=False)
    save_json(out / "metrics.json", slices(df, p))
    cfg["threshold"] = best_threshold(y, p.set_index("id").loc[df.id, "score"])
    model = train(args.base, tok, tokens, y, np.arange(len(df)), cfg)
    path = Path(args.model)
    model.save_pretrained(path / "weights", safe_serialization=True)
    tok.save_pretrained(path / "weights")
    save_json(path / "config.json", cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/public.parquet")
    ap.add_argument("--base", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--length", type=int, default=384)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default="runs/encoder")
    ap.add_argument("--model", default="models/encoder")
    run(ap.parse_args())
