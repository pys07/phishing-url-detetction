import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from comparision import evaluate_predictions


class ComparisonTests(unittest.TestCase):
    def test_duplicate_url_matching_uses_occurrence_index(self):
        df_orig = pd.DataFrame(
            {
                "url": ["https://a.com", "https://a.com", "https://b.com"],
                "label": [1, 0, 1],
            }
        )
        df_pred = pd.DataFrame(
            {
                "url": ["https://a.com", "https://a.com", "https://b.com"],
                "predicted_label": [1, 1, 1],
            }
        )

        with tempfile.TemporaryDirectory() as td:
            orig_path = os.path.join(td, "orig.csv")
            pred_path = os.path.join(td, "pred.csv")
            df_orig.to_csv(orig_path, index=False)
            df_pred.to_csv(pred_path, index=False)

            merged = evaluate_predictions(orig_path, pred_path)

        self.assertEqual(len(merged), 3)
        self.assertEqual(int(merged["correct"].sum()), 2)


if __name__ == "__main__":
    unittest.main()
