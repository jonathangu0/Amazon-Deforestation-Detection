"""Regression checks for the archived figures. No ML dependencies required."""
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from scripts.recompute_metrics import ROOT, generate, reconstruct


class HistoricalMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows, summary = reconstruct()
        cls.rows = {(r["model"], r["label"]): r for r in rows}
        cls.summary = {r["model"]: r for r in summary}

    def test_headline_results(self):
        self.assertEqual(len(self.rows), 68)
        expected = {
            "Baseline": (0.4921, 0.8305, 0.1176),
            "Augmentation": (0.5209, 0.8257, 0.2088),
            "Pretrained subset": (0.5226, 0.8343, 0.2036),
            "Pretrained full": (0.5868, 0.8552, 0.3233),
        }
        for model, scores in expected.items():
            run = self.summary[model]
            actual = tuple(round(run[k], 4) for k in ("macro_f1", "micro_f1", "rare_macro_f1"))
            self.assertEqual(actual, scores)
        full = self.summary["Pretrained full"]
        self.assertEqual(round(full["macro_gain_pct"], 1), 19.3)
        self.assertEqual(round(full["rare_multiple"], 2), 2.75)

    def test_rare_labels_and_zero_predictions(self):
        self.assertEqual({label for (_, label), row in self.rows.items() if row["rare"]},
                         {"artisinal_mine", "selective_logging", "blooming",
                          "conventional_mine", "blow_down", "slash_burn"})
        for model in self.summary:
            self.assertEqual(self.rows[model, "slash_burn"]["f1"], 0)
        self.assertEqual(self.rows["Baseline", "selective_logging"]["tp"], 4)
        self.assertEqual(self.rows["Pretrained full", "selective_logging"]["tp"], 33)

    def test_figure_corrections(self):
        primary = self.rows["Pretrained full", "primary"]
        self.assertEqual(round(primary["f1"], 3), 0.979)
        self.assertAlmostEqual(primary["always_positive_f1"], 2 * 7503 / (8109 + 7503))
        self.assertEqual(round(self.rows["Pretrained full", "agriculture"]["f1"], 3), 0.801)
        self.assertEqual(self.rows["Augmentation", "agriculture"]["tp"], 2322)

    def test_published_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            generate(Path(folder))
            for filename in ("summary.csv", "per_class.csv", "overall.svg", "rare.svg"):
                path = Path(folder) / filename
                if path.suffix == ".svg":
                    ElementTree.parse(path)
                self.assertEqual(path.read_bytes(), (ROOT / "results" / filename).read_bytes())


if __name__ == "__main__":
    unittest.main()
