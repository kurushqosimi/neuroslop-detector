"""Estimate prevalence with held-out calibration and uncertainty in q, TPR and FPR."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from common import SEED, documents

N = 5000


def posterior(rng, outcomes):
    # Jeffreys intervals stay informative even with zero events in a small cell.
    pos = int(outcomes.sum())
    return rng.beta(.5 + pos, .5 + len(outcomes) - pos, N)


def estimate(crawl, calib):
    rng = np.random.default_rng(SEED)
    estimates, diagnostic = [], []
    for lang, data in crawl.groupby("lang"):
        sample = calib[calib.lang == lang]
        human = sample.loc[sample.label == 0, "pred"]
        llm = sample.loc[sample.label == 1, "pred"]
        tp = llm.mean()
        t = posterior(rng, llm)
        print(lang, "FPR", human.mean(), "TPR", tp)
        top = data.domain.value_counts().head(10).index
        for year, year_data in data.groupby("year"):
            if "year" in sample.columns:
                # Leave the reported year out. Draw a whole historical year to
                # propagate plausible variation of the false alarm rate over time.
                ref = sample[(sample.label == 0) & (sample.year != year)]
                fp = ref.pred.mean()
                draws = [posterior(rng, part.pred) for _, part in ref.groupby("year")]
                f = np.stack(draws)[rng.integers(len(draws), size=N), np.arange(N)]
            else:
                fp, f = human.mean(), posterior(rng, human)
            if not tp > fp:
                raise ValueError(f"Unidentifiable correction for {lang}")
            cells = [("ALL", year_data)]
            cells.extend(year_data[year_data.domain.isin(top)].groupby("domain"))
            for domain, cell in cells:
                q = cell.pred.mean()
                raw_est = (q - fp) / (tp - fp)
                qdraw = posterior(rng, cell.pred)
                # Account for dump variation on top of within-cell sampling noise.
                block = cell.groupby("cluster").pred.agg(["sum", "count"]).to_numpy()
                if len(block) > 1:
                    b = block[rng.integers(len(block), size=(N, len(block)))].sum(1)
                    qdraw = rng.beta(.5 + b[:, 0], .5 + b[:, 1] - b[:, 0])
                ok = t > f
                corrected = np.clip((qdraw[ok] - f[ok]) / (t[ok] - f[ok]), 0, 1)
                lo, hi = np.quantile(corrected, [.025, .975])
                estimates.append([year, lang, domain, len(cell), q, np.clip(raw_est, 0, 1), lo, hi])
                diagnostic.append([year, lang, domain, len(block), fp, tp, raw_est])
    columns = "year lang domain n_docs raw_share corrected_share ci_low ci_high".split()
    out = pd.DataFrame(estimates, columns=columns)
    info = pd.DataFrame(diagnostic, columns="year lang domain clusters fpr tpr unclipped".split())
    return out, info


if __name__ == "__main__":
    d = pd.read_csv("data/crawl/scores.csv.gz", keep_default_na=False)
    labels = documents("data/public.parquet")
    cal = labels.merge(pd.read_csv("runs/style/oof.csv", dtype={"id": str}), on="id", validate="one_to_one")
    threshold = json.loads(Path("models/style/config.json").read_text())["threshold"]
    cal["pred"] = (cal.score >= threshold).astype(int)
    out, info = estimate(d, cal)
    out.to_csv("runs/cc_public.csv", index=False, float_format="%.8f")
    info.to_csv("runs/cc_public_diagnostics.csv", index=False)
    # Negative control: does a simple change in threshold suffice?
    controls = pd.read_csv("data/controls/controls.csv")
    pos = controls[controls.domain.eq("calibration") & controls.keep].copy()
    cuts = d[d.year <= 2019].groupby("lang").score.quantile(.95)
    d["pred"] = (d.score >= d.lang.map(cuts)).astype(int)
    human = d[d.year == 2020][["lang", "pred"]].assign(label=0)
    pos["pred"] = (pos.variant_score >= pos.lang.map(cuts)).astype(int)
    cal = pd.concat([human, pos[["lang", "pred"]].assign(label=1)])
    cuts.to_csv("runs/cc_thresholds.csv")
    cal.groupby(["lang", "label"]).pred.agg(["mean", "size"]).to_csv("runs/cc_threshold_check.csv")
    # Fixed window and paired in-domain training, with out-of-fold TPR.
    d = pd.read_csv("data/crawl/windows.csv.gz", keep_default_na=False)
    paired = pd.read_csv("data/controls/window_controls.csv")
    paired["pred"] = (paired.score >= .5).astype(int)
    human = d[d.year <= 2020][["year", "lang", "pred"]].assign(label=0)
    pos = paired[paired.label == 1][["lang", "pred", "label"]]
    cal = pd.concat([human, pos])
    out, info = estimate(d, cal)
    out.to_csv("cc_share.csv", index=False, float_format="%.8f")
    info.to_csv("runs/cc_diagnostics.csv", index=False)
    print(out[out.domain == "ALL"].round(4).to_string(index=False))
