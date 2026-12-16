"""Generate a deterministic SYNTHETIC scene, not a real-world benchmark."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def generate(output: Path) -> None:
    """Project a printed-looking page into a known, uncluttered quadrilateral."""
    rng = np.random.default_rng(42)
    height, width = 1000, 1400
    yy, xx = np.mgrid[:height, :width]
    background = 47 + 12 * xx / width + 8 * yy / height
    background += rng.normal(0, 1.5, (height, width))
    scene = np.repeat(np.clip(background, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
    cv2.circle(scene, (120, 155), 60, (95, 80, 65), -1, cv2.LINE_AA)
    cv2.ellipse(scene, (1270, 740), (65, 110), 15, 0, 360, (70, 90, 75), -1)
    page = np.full((820, 620, 3), 242, dtype=np.uint8)
    cv2.putText(page, "SYNTHETIC DOCUMENT", (35, 75), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(page, "Classical Computer Vision", (35, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.line(page, (35, 140), (585, 140), (40, 40, 40), 2)
    lines = [
        "1. Gaussian smoothing (manual NumPy)",
        "2. Sobel gradients (manual NumPy)",
        "3. Canny edges (OpenCV)",
        "4. Contours and quadrilateral ranking",
        "5. Homography and perspective warp",
        "Known corners; controlled lighting.",
        "Not evidence of real-photo accuracy.",
    ]
    for index, text in enumerate(lines):
        cv2.putText(page, text, (35, 195 + 52 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (35, 35, 35), 1, cv2.LINE_AA)
    for x, y, color in [(32, 30, (0, 0, 200)), (585, 30, (0, 150, 0)),
                        (585, 785, (200, 0, 0)), (32, 785, (0, 160, 200))]:
        cv2.circle(page, (x, y), 10, color, -1)
    cv2.rectangle(page, (55, 590), (565, 720), (150, 150, 150), 2)
    cv2.putText(page, "Controlled synthetic test", (80, 660),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 50), 2, cv2.LINE_AA)
    source = np.array([[0, 0], [619, 0], [619, 819], [0, 819]], dtype=np.float32)
    corners = np.array([[340, 90], [1035, 155], [1130, 875], [215, 915]],
                       dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, corners)
    warped = cv2.warpPerspective(page, matrix, (width, height))
    mask = cv2.warpPerspective(np.full(page.shape[:2], 255, dtype=np.uint8),
                               matrix, (width, height))
    alpha = mask.astype(np.float64)[:, :, None] / 255.0
    scene = np.clip(warped.astype(np.float64) + scene * (1 - alpha), 0, 255).astype(np.uint8)
    cv2.putText(scene, "SYNTHETIC INPUT", (20, 970), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (210, 210, 210), 2, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, image in ((output, scene), (output.with_name(output.stem + "_flat.png"), page)):
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Could not save synthetic image: {path}")
    truth = {"synthetic": True, "seed": 42, "image_size_wh": [width, height],
             "page_size_wh": [620, 820], "corners_tl_tr_br_bl": corners.tolist()}
    output.with_suffix(".json").write_text(json.dumps(truth, indent=2) + "\n",
                                           encoding="utf-8")
    print(f"Saved SYNTHETIC scene and known corners: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("samples/synthetic_document.jpg"))
    generate(parser.parse_args().output)
