from pathlib import Path
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from gui import ScannerApp, STAGES

ROOT = Path(__file__).resolve().parents[1]


class GuiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = ScannerApp(self.root, Path(self.directory.name))

    def tearDown(self):
        if self.app.process is not None:
            self.app.process.terminate()
            self.app.process.communicate(timeout=10)
        self.root.destroy()
        self.directory.cleanup()

    def wait_for_scan(self):
        deadline = time.monotonic() + 30
        while self.app.process is not None and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.02)
        self.assertIsNone(self.app.process, "GUI scan did not finish in 30 seconds")

    @patch("gui.messagebox.showerror")
    def test_scan_stage_selection_and_new_image_clear_stale_previews(self, error_dialog):
        self.app.load_input(ROOT / "samples" / "synthetic_document.jpg")
        self.app.start_scan()
        self.assertEqual(str(self.app.scan_button["state"]), "disabled")
        self.wait_for_scan()
        error_dialog.assert_not_called()
        self.assertEqual(set(self.app.images), {"before", "after", "stage"})
        self.assertTrue(self.app.output_path.is_file())
        self.assertEqual(self.app.images["after"].size, (914, 832))
        for stage in STAGES:
            self.app.stage.set(stage)
            self.app.show_stage()
            self.assertIn("stage", self.app.images)
        self.app.load_input(ROOT / "samples" / "synthetic_document.jpg")
        self.assertEqual(set(self.app.images), {"before"})
        self.assertEqual(str(self.app.stage_picker["state"]), "disabled")
        self.assertEqual(tuple(self.app.stage_picker["values"]), ())

    @patch("gui.messagebox.showerror")
    def test_failed_scan_shows_error_without_previous_result(self, error_dialog):
        path = Path(self.directory.name) / "blank.png"
        cv2.imwrite(str(path), np.full((200, 200, 3), 127, dtype=np.uint8))
        self.app.load_input(path)
        self.app.start_scan()
        self.wait_for_scan()
        error_dialog.assert_called_once()
        self.assertIn("Scan failed", self.app.status.get())
        self.assertIn("No plausible four-corner document", self.app.status.get())
        self.assertNotIn("INFO:", self.app.status.get())
        self.assertNotIn("component_rmse", self.app.status.get())
        self.assertNotIn("Any pre-existing", self.app.status.get())
        self.assertIn("Saved stages:", self.app.status.get())
        self.assertEqual(set(self.app.images), {"before", "stage"})
        self.assertFalse(self.app.output_path.exists())
        self.assertEqual(str(self.app.stage_picker["state"]), "readonly")
        available = tuple(self.app.stage_picker["values"])
        self.assertEqual(available, tuple(title for title in STAGES if title != "Detected boundary"))
        for stage in available:
            self.app.stage.set(stage)
            self.assertTrue(self.app.show_stage())
        self.assertEqual(str(self.app.scan_button["state"]), "normal")

    @patch("gui.messagebox.showerror")
    def test_failure_after_boundary_selection_switches_to_available_stage(self, error_dialog):
        self.app.load_input(ROOT / "samples" / "synthetic_document.jpg")
        self.app.start_scan()
        self.wait_for_scan()
        self.app.stage.set("Detected boundary")
        self.assertTrue(self.app.show_stage())
        blank = Path(self.directory.name) / "blank.png"
        cv2.imwrite(str(blank), np.full((200, 200, 3), 127, dtype=np.uint8))
        self.app.load_input(blank)
        self.app.start_scan()
        self.wait_for_scan()
        self.assertEqual(self.app.stage.get(), "Canny edges (OpenCV)")
        self.assertNotIn("after", self.app.images)
        self.assertIn("stage", self.app.images)
        error_dialog.assert_called_once()

    @patch("gui.messagebox.showerror")
    def test_invalid_input_disables_scanning_and_clears_previous_image(self, error_dialog):
        self.app.load_input(ROOT / "samples" / "synthetic_document.jpg")
        self.app.load_input(Path(self.directory.name) / "missing.jpg")
        error_dialog.assert_called_once()
        self.assertIsNone(self.app.input_path)
        self.assertEqual(self.app.images, {})
        self.assertEqual(str(self.app.scan_button["state"]), "disabled")


if __name__ == "__main__":
    unittest.main()
