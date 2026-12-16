import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from main import run_scan
from samples.generate_synthetic import generate
from scanner.detection import DetectionError, find_document

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_synthetic_end_to_end_and_scaled_corner_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "synthetic.jpg"
            generate(source)
            output = root / "nested" / "scan.jpg"
            report = run_scan(source, output)
            truth = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
            error = np.linalg.norm(np.array(report["corners_original_tl_tr_br_bl"])
                                   - truth["corners_tl_tr_br_bl"], axis=1)
            self.assertLess(float(error.max()), 6.0)
            self.assertLess(report["sobel_comparison"]["component_rmse"], 1e-10)
            self.assertIsNotNone(cv2.imread(str(output)))
            intermediates = output.parent / "scan_intermediates"
            self.assertEqual(len(list(intermediates.glob("*.png"))), 7)
            self.assertTrue((intermediates / "report.json").is_file())

    def test_blank_tiny_and_frame_contours_are_not_documents(self):
        blank = np.zeros((300, 400), dtype=np.uint8)
        tiny = blank.copy()
        cv2.rectangle(tiny, (150, 120), (160, 130), 255, 1)
        frame = blank.copy()
        cv2.rectangle(frame, (1, 1), (398, 298), 255, 1)
        for edges in (blank, tiny, frame):
            with self.subTest(edge_pixels=np.count_nonzero(edges)):
                with self.assertRaises(DetectionError):
                    find_document(edges)

    def test_more_plausible_quad_beats_larger_skewed_quad(self):
        edges = np.zeros((800, 1200), dtype=np.uint8)
        skewed = np.array([[20, 40], [710, 40], [680, 740], [600, 740]], dtype=np.int32)
        page = np.array([[790, 180], [1140, 180], [1140, 660], [790, 660]], dtype=np.int32)
        self.assertGreater(cv2.contourArea(skewed), cv2.contourArea(page))
        cv2.polylines(edges, [skewed, page], True, 255, 1)
        selected, _ = find_document(edges)
        np.testing.assert_allclose(selected.corners, page, atol=2)

    def test_cli_missing_corrupt_blank_and_small_inputs_fail_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corrupt = root / "corrupt.jpg"
            corrupt.write_bytes(b"not an image")
            blank, small = root / "blank.png", root / "small.png"
            cv2.imwrite(str(blank), np.full((200, 200, 3), 127, dtype=np.uint8))
            cv2.imwrite(str(small), np.zeros((8, 8, 3), dtype=np.uint8))
            for source in (root / "missing.jpg", corrupt, blank, small):
                with self.subTest(source=source.name):
                    output = root / (source.stem + "_scan.jpg")
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "main.py"), "--input", str(source),
                         "--output", str(output)],
                        capture_output=True, text=True, cwd=ROOT, check=False,
                    )
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("ERROR:", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertFalse(output.exists())

    def test_input_overwrite_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Input must not"):
            run_scan(Path("same.jpg"), Path("same.jpg"))


if __name__ == "__main__":
    unittest.main()
