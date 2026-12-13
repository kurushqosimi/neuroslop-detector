import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from common import best_threshold, documents, groups, metrics, normalize, partitions, predictions, slices
from evaluate import evaluate
from features import features, windows
from predict import infer
from corpus import prepare, assemble
from share import estimate


class Unit(unittest.TestCase):
    def test_strip(self):
        for t in ["", "hi", "я \r\nтекст", "🪸" * 650000, "a\n\nb"]:
            self.assertEqual(features(t), features("\n" + t + " \n"))
            self.assertLessEqual(len(windows(t)), 18002)
            self.assertTrue(np.isfinite(list(features(t).values())).all())

    def test_groups(self):
        d = pd.DataFrame(dict(text=["A", "B", "b!", "C", "D"],
                          url=["http://abc.org/a", "https://www.abc.org/b", "", "", ""],
                          group_id=["a", "b", "c", "c", "d"]))
        g = groups(d)
        self.assertEqual(len(set(g[:4])), 1)
        self.assertNotEqual(g[0], g[4])

    def test_threshold(self):
        self.assertEqual(best_threshold([0, 0, 1, 1], [.2, .4, .45, .6]), .45)
        with self.assertRaises(ValueError):
            predictions(["a"], [np.nan], 0.)

    def test_correction(self):
        cal = pd.DataFrame(dict(lang=["ru"] * 20, label=[0] * 10 + [1] * 10,
                                pred=[1] + [0] * 9 + [1] * 9 + [0]))
        cc = pd.DataFrame(dict(lang=["ru"] * 4, domain=["abc"] * 4, cluster=["one"] * 4,
                               year=[2020] * 4, pred=[0, 0, 1, 1]))
        out, _ = estimate(cc, cal)
        self.assertAlmostEqual(out.corrected_share.iloc[0], .5)
        self.assertTrue(out.ci_low.between(0, 1).all())


@unittest.skipUnless(Path("data/public.parquet").exists(), "public.parquet missing")
class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = documents("data/public.parquet")

    def test_partitions(self):
        g, fold = partitions(self.df)
        for k in set(fold):
            self.assertFalse(set(g[fold == k]) & set(g[fold != k]))

    def test_predict(self):
        sample = documents("data/sample_input.jsonl")
        for model in ["style", "tfidf"]:
            folder = Path("models") / model
            if not folder.exists():
                self.skipTest("Train CPU models first")
            p = infer(sample, folder)
            repeat = infer(sample.assign(text=sample.text.map(normalize)), folder)
            self.assertEqual(p.id.tolist(), sample.id.tolist())
            pd.testing.assert_frame_equal(p, repeat, check_exact=True)

    def test_official(self):
        for file in Path("runs").glob("*/oof.csv"):
            p = pd.read_csv(file, dtype={"id": str})
            ref = evaluate(self.df, p, n_boot=0)
            mine = slices(self.df, p)
            for name in ["pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1", "worst_generator_roc_auc"]:
                self.assertAlmostEqual(ref[name], mine[name])

    def test_pairs(self):
        original, jobs = prepare(self.df, 12, ["g1", "g2", "g3"])
        self.assertEqual(jobs.groupby(["lang", "task", "generator"]).size().min(), 1)
        mock = pd.DataFrame(dict(id=jobs.id, text=["Example " * 50 + str(i) for i in range(len(jobs))]))
        d = assemble(original, jobs, mock)
        self.assertTrue(d.groupby("group_id").split.nunique().eq(1).all())
        self.assertTrue(d.groupby("group_id").label.sum().eq(1).all())


if __name__ == "__main__":
    unittest.main()
