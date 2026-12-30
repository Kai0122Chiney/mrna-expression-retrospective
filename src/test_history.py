"""无需下载文件。用小型数组验证分段、窗口边界和指标解释。"""
import unittest
import pandas as pd
import numpy as np
from history import matrix, transform
from continuous import metrics
from features import windows, COMPLEMENT


class HistoryTests(unittest.TestCase):
    def test_order(self):
        y, _ = transform([4, 1, 2, 8])
        self.assertEqual(y.min(), 0)
        self.assertEqual(y.max(), 1)
        self.assertEqual(y.argsort().tolist(), [1, 2, 0, 3])

    def test_segments(self):
        # 每个窗口只映射到一个整数，便于手算并排查方向。
        lookup = {k: np.arange(4**k).reshape(-1, 1) for k in (3, 8)}
        frame = pd.DataFrame([dict(left="ACGT", coding="ACGTACGT", right="G")])
        a = matrix(frame, lookup, "early")[0]
        np.testing.assert_array_equal(a, [6, 0, 0, 50])
        b = matrix(frame, lookup, "paper")[0]
        np.testing.assert_array_equal(b, [windows("TGCA", 3).sum(),
                                          windows("ACGTACGT".translate(COMPLEMENT), 8)[0], 0, 50])

    def test_calibration(self):
        m = metrics([1, 2, 3], [4, 5, 6])
        self.assertAlmostEqual(m["Pearson_squared"], 1.0)
        self.assertLess(m["R2"], 0)


if __name__ == "__main__":
    unittest.main()
