"""Optional Tkinter viewer; the scanner CLI remains usable without a display."""

import argparse
from datetime import datetime
import logging
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

from PIL import Image, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("scanner.gui")
STAGES = {
    "Grayscale (OpenCV)": "02_grayscale.png",
    "Gaussian blur (manual)": "03_blurred.png",
    "Sobel magnitude (manual)": "04_sobel_magnitude.png",
    "Canny edges (OpenCV)": "05_canny_edges.png",
    "Detected boundary": "06_detected_quadrilateral.png",
}


class ScannerApp:
    """Run the existing CLI asynchronously and preview only the current run."""

    def __init__(self, root: tk.Tk, output_root: Path = ROOT / "outputs" / "gui"):
        self.root = root
        self.output_root = output_root
        self.input_path: Path | None = None
        self.output_path: Path | None = None
        self.process: subprocess.Popen[str] | None = None
        self.images: dict[str, Image.Image] = {}
        self.photos: dict[str, ImageTk.PhotoImage] = {}
        self.labels: dict[str, ttk.Label] = {}
        root.title("Classical Document Scanner")
        root.geometry("1200x720")
        root.minsize(850, 550)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)

        toolbar = ttk.Frame(root, padding=12)
        toolbar.grid(row=0, column=0, sticky="ew")
        self.open_button = ttk.Button(toolbar, text="Choose image...", command=self.choose_image)
        self.open_button.pack(side="left")
        self.scan_button = ttk.Button(toolbar, text="Scan", command=self.start_scan,
                                      state="disabled")
        self.scan_button.pack(side="left", padx=8)
        self.source_text = tk.StringVar(value="Choose a document photo or the synthetic sample.")
        ttk.Label(toolbar, textvariable=self.source_text).pack(side="left", padx=8)
        ttk.Label(root, text="Before / after plus intermediate stages - previews fit without stretching.",
                  padding=(12, 0, 12, 8)).grid(row=1, column=0, sticky="w")

        panels = ttk.Frame(root, padding=(12, 0))
        panels.grid(row=2, column=0, sticky="nsew")
        panels.rowconfigure(1, weight=1)
        for column, (key, title) in enumerate((
            ("before", "Before - original"), ("after", "After - corrected"),
            ("stage", "Intermediate stage"),
        )):
            panels.columnconfigure(column, weight=1, uniform="previews")
            ttk.Label(panels, text=title, anchor="center").grid(
                row=0, column=column, sticky="ew", pady=6
            )
            frame = ttk.Frame(panels, relief="sunken", borderwidth=1)
            frame.grid(row=1, column=column, sticky="nsew", padx=4)
            frame.columnconfigure(0, weight=1)
            frame.rowconfigure(0, weight=1)
            label = ttk.Label(frame, text="No image", anchor="center")
            label.grid(row=0, column=0, sticky="nsew")
            frame.bind("<Configure>", lambda event, slot=key: self.render(slot, event.width, event.height))
            self.labels[key] = label

        controls = ttk.Frame(root, padding=12)
        controls.grid(row=3, column=0, sticky="ew")
        ttk.Label(controls, text="Intermediate:").pack(side="left")
        self.stage = tk.StringVar(value="Canny edges (OpenCV)")
        self.stage_picker = ttk.Combobox(controls, textvariable=self.stage,
                                         values=(), state="disabled", width=30)
        self.stage_picker.pack(side="left", padx=8)
        self.stage_picker.bind("<<ComboboxSelected>>", self.show_stage)
        self.progress = ttk.Progressbar(controls, mode="indeterminate", length=180)
        self.progress.pack(side="right")
        self.status = tk.StringVar(value="Ready. The included sample is synthetic, not a real-photo benchmark.")
        ttk.Label(root, textvariable=self.status, wraplength=1100, padding=(12, 0, 12, 12)).grid(
            row=4, column=0, sticky="ew"
        )

    def clear_results(self) -> None:
        """Do not show results from a different image or a previous attempt."""
        self.stage_picker.configure(state="disabled", values=())
        for key in ("after", "stage"):
            self.images.pop(key, None)
            self.photos.pop(key, None)
            self.labels[key].configure(image="", text="No result for this run")

    def set_preview(self, key: str, path: Path) -> None:
        with Image.open(path) as image:
            self.images[key] = image.convert("RGB")
        frame = self.labels[key].master
        self.render(key, frame.winfo_width(), frame.winfo_height())

    def render(self, key: str, width: int, height: int) -> None:
        image = self.images.get(key)
        if image is None:
            return
        fitted = ImageOps.contain(image, (max(1, width - 12), max(1, height - 12)),
                                  Image.Resampling.LANCZOS)
        self.photos[key] = ImageTk.PhotoImage(fitted, master=self.root)
        self.labels[key].configure(image=self.photos[key], text="")

    def choose_image(self) -> None:
        filename = filedialog.askopenfilename(
            parent=self.root, title="Choose a document photograph",
            initialdir=ROOT / "samples",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("All files", "*.*")],
        )
        if filename:
            self.load_input(Path(filename))

    def load_input(self, path: Path) -> None:
        self.clear_results()
        self.input_path = None
        self.scan_button.configure(state="disabled")
        self.images.pop("before", None)
        self.photos.pop("before", None)
        self.labels["before"].configure(image="", text="No image")
        try:
            self.set_preview("before", path)
        except (OSError, ValueError) as error:
            self.show_error(f"Cannot open image: {error}")
            return
        self.input_path = path.resolve()
        self.source_text.set(path.name)
        self.status.set("Image loaded. Click Scan. Outputs are saved in a new folder for each run.")
        self.scan_button.configure(state="normal")

    def show_error(self, message: str) -> None:
        LOGGER.error("%s", message)
        self.status.set(message)
        messagebox.showerror("Scanner error", message, parent=self.root)

    def start_scan(self) -> None:
        if self.input_path is None or self.process is not None:
            return
        self.clear_results()
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        self.output_path = self.output_root / run_name / "scan.png"
        try:
            self.process = subprocess.Popen(
                [sys.executable, str(ROOT / "main.py"), "--input", str(self.input_path),
                 "--output", str(self.output_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace",
            )
        except OSError as error:
            self.show_error(f"Could not start scanner: {error}")
            return
        self.open_button.configure(state="disabled")
        self.scan_button.configure(state="disabled")
        self.progress.start(15)
        self.status.set("Scanning... Manual Gaussian/Sobel, Canny, contour ranking, perspective warp.")
        self.root.after(100, self.poll_scan)

    def poll_scan(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            self.root.after(100, self.poll_scan)
            return
        process, self.process = self.process, None
        _, errors = process.communicate()
        self.progress.stop()
        self.open_button.configure(state="normal")
        self.scan_button.configure(state="normal")
        assert self.output_path is not None
        intermediate_dir = self.output_path.parent / "scan_intermediates"
        available = [title for title, filename in STAGES.items()
                     if (intermediate_dir / filename).is_file()]
        self.stage_picker.configure(values=available,
                                    state="readonly" if available else "disabled")
        if available and self.stage.get() not in available:
            self.stage.set("Canny edges (OpenCV)" if "Canny edges (OpenCV)" in available
                           else available[0])
        if process.returncode != 0:
            LOGGER.error("Scanner process failed:\n%s", errors.strip())
            if available:
                self.show_stage()
            reason = next(
                (line.removeprefix("ERROR:").strip() for line in errors.splitlines()
                 if line.startswith("ERROR:")),
                f"Scanner exited with code {process.returncode}; see terminal for details.",
            )
            diagnostics = (
                f"Completed stages are available in the Intermediate selector.\n"
                f"Saved stages: {intermediate_dir}"
                if available else "No intermediate stages were saved."
            )
            self.show_error(
                f"Scan failed; no corrected image is shown.\n{reason}\n\n{diagnostics}"
            )
            return
        try:
            self.set_preview("after", self.output_path)
            if not available:
                raise ValueError(f"No saved intermediate previews found in {intermediate_dir}")
            if not self.show_stage():
                return
        except (OSError, ValueError) as error:
            self.clear_results()
            self.show_error(f"Scan completed, but its preview could not be loaded: {error}")
            return
        self.status.set(f"Saved: {self.output_path} | Select an intermediate stage to inspect the pipeline.")

    def show_stage(self, event: object = None) -> bool:
        if self.output_path is None:
            return False
        path = self.output_path.parent / "scan_intermediates" / STAGES[self.stage.get()]
        try:
            self.set_preview("stage", path)
        except (OSError, ValueError) as error:
            self.images.pop("stage", None)
            self.photos.pop("stage", None)
            self.labels["stage"].configure(image="", text="Preview unavailable")
            self.show_error(f"Cannot load intermediate image: {error}")
            return False
        return True

    def close(self) -> None:
        if self.process is not None:
            messagebox.showinfo("Scan in progress", "Please wait for this scan to finish before closing.",
                                parent=self.root)
            return
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional image to preview on startup")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    root = tk.Tk()
    app = ScannerApp(root)
    if args.input:
        app.load_input(args.input)
    root.mainloop()


if __name__ == "__main__":
    main()
