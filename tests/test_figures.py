"""Check the two aggregate figures without model weights or data files from CODEBRIM."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import pypdfium2 as pdfium

from analysis import figure3, figure4
from analysis.figure_style import WIDTH_PT
from analysis.tables import get_tables


class TestAggregateFigures(unittest.TestCase):
    def test_directed_edges(self):
        gates, (prior, _, adjacency), stats = figure3.load()
        self.assertEqual(list(gates), ["43", "44", "45", "46", "47"])
        self.assertAlmostEqual(gates["43"], -0.75151033)
        self.assertAlmostEqual(prior[1, 3], 0.692164)
        self.assertAlmostEqual(adjacency[1, 3], 0.201404)
        self.assertEqual(stats[0][0], "Spall. ← Bars")
        self.assertAlmostEqual(stats[0][1], 2775 / 3080)
        self.assertAlmostEqual(stats[2][1], 1.0)
        self.assertAlmostEqual(stats[-2][1], 1654 / 43120)
        self.assertAlmostEqual(stats[-1][1], 505 / 30800)

    def test_panel_values(self):
        data = figure4.extract(get_tables())
        frozen = data["frozen_pp"]["Test"]["A − C"]
        independent = data["independent_pp"]["Test"]
        self.assertEqual((frozen["mean"], frozen["CI"]), (1.272, [0.255, 2.289]))
        self.assertEqual((independent["mean"], independent["CI"]), (0.190, [-1.801, 2.181]))
        self.assertEqual(data["scores_pct"]["F1"]["Crack"]["LSR"]["mean"], 75.86)
        self.assertEqual(data["exclusive"][-1], {"n": 632, "LSR": 48.8, "PriorBridge": 50.0})

    def test_reject_swapped_columns(self):
        tables = deepcopy(get_tables())
        header = tables["S8"][0]
        header[4], header[5] = header[5], header[4]
        with self.assertRaisesRegex(ValueError, "exclusive hit columns"):
            figure4.extract(tables)

    def test_exports(self):
        with TemporaryDirectory() as tmp:
            for number, module, height in [(3, figure3, 394), (4, figure4, 428)]:
                with self.subTest(figure=number):
                    module.main(["--out", tmp, "--svg"])
                    base = Path(tmp) / f"Figure{number}"
                    with pdfium.PdfDocument(str(base.with_suffix(".pdf"))) as doc:
                        self.assertEqual(len(doc), 1)
                        page = doc[0]
                        self.assertAlmostEqual(page.get_width(), WIDTH_PT, places=2)
                        self.assertAlmostEqual(page.get_height(), height, places=2)
                    with Image.open(base.with_suffix(".png")) as image:
                        self.assertAlmostEqual(image.width, WIDTH_PT * 600 / 72, delta=1)
                        self.assertAlmostEqual(image.height, height * 600 / 72, delta=1)
                    self.assertIn("<text", base.with_suffix(".svg").read_text(encoding="utf-8"))
