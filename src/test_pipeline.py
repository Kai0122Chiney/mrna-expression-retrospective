"""既检查小例子，也用生成的文件核对样本和预测是否一一对应。"""
import unittest
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sources import OUT
from pair import summarize
from transcripts import spans, inspect
from features import split, windows
from evaluate import groups, splits
from continuous import metrics


class UnitTests(unittest.TestCase):
    def test_strands(self):
        exons = [(1, 8), (15, 29)]
        cds = [(4, 8), (15, 24)]
        self.assertEqual(spans(exons, cds, "+"), (3, 15, 5))
        self.assertEqual(spans(exons, cds, "-"), (5, 15, 3))

    def test_format(self):
        self.assertEqual(inspect("AGTC", (0, 3, 1)), "missing_region")
        self.assertEqual(inspect("AGNC", (1, 2, 1)), "non_acgt")
        self.assertEqual(split("aACGt"), ("A", "ACG", "T"))
        with self.assertRaises(ValueError):
            split("agacgt")

    def test_window(self):
        self.assertEqual(windows("ACGT", 3).tolist(), [6, 27])
        self.assertEqual(windows("T"*8, 8).tolist(), [65535])
        self.assertEqual(windows("AC", 3).size, 0)

    def test_ratio(self):
        t = summarize(pd.DataFrame([[1., 2.], [0., 0.]]),
                      pd.DataFrame([[0., 2.], [0., 0.]]), human=True)
        self.assertEqual(t.valid_pairs.tolist(), [1, 0])
        self.assertEqual(t.median_of_ratios.iloc[0], 2)
        self.assertTrue(np.isnan(t.median_of_ratios.iloc[1]))

    def test_cutoffs(self):
        vals = np.array([.45, .55, .65])
        self.assertEqual(groups(vals, "human").tolist(), [0, -1, 1])
        self.assertEqual(groups(vals, "mouse").tolist(), [0, -1, 1])


@unittest.skipUnless((OUT / "metrics.json").exists(), "请先完成二分类")
class OutputTests(unittest.TestCase):
    def test_prediction_identity(self):
        summary = json.loads((OUT / "metrics.json").read_text())
        for sp in ("human", "mouse"):
            lab = pd.read_csv(OUT / f"{sp}_labels.csv").set_index("gene")
            pred = pd.read_csv(OUT / f"{sp}_predictions.csv").set_index("gene")
            included = lab[lab.class_median_of_ratios >= 0]
            self.assertTrue(pred.index.is_unique)
            self.assertTrue(included.index.equals(pred.index))
            np.testing.assert_array_equal(included.class_median_of_ratios, pred.label)
            if sp == "human":
                for fold, (train, test) in enumerate(splits(pred.label.to_numpy()), 1):
                    self.assertFalse(set(train) & set(test))
                    np.testing.assert_array_equal(np.flatnonzero(pred.fold == fold), test)
                for key, auc in summary[sp]["oof_auc"].items():
                    y = pred.shuffled_label if key == "shuffled" else pred.label
                    self.assertAlmostEqual(roc_auc_score(y, pred[key]), auc)
            else:
                self.assertAlmostEqual(roc_auc_score(pred.label, pred.SVR), summary[sp]["external_auc"])

    @unittest.skipUnless((OUT / "continuous.json").exists(), "请先完成连续值预测")
    def test_regression(self):
        summary = json.loads((OUT / "continuous.json").read_text())
        for sp in ("human", "mouse"):
            data = pd.read_csv(OUT / f"{sp}_continuous.csv").set_index("gene")
            lab = pd.read_csv(OUT / f"{sp}_labels.csv").set_index("gene")
            self.assertTrue(data.index.equals(lab.index))
            np.testing.assert_allclose(data.target, lab.scaled_median_of_ratios)
            expected = summary["human_runs"] if sp == "human" else [summary["mouse"]]
            self.assertEqual(len(expected), data.shape[1]-1)
            for col, actual in zip(data.columns[1:], expected):
                for key, v in metrics(data.target, data[col]).items():
                    self.assertAlmostEqual(v, actual[key])


if __name__ == "__main__":
    unittest.main()
