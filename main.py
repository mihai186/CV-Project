"""Command-line document scanner. No windows, network services, or OCR."""

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from scanner.detection import find_document
from scanner.edges import (
    canny_edges, compare_sobel, magnitude_visualization, sobel_gradients,
)
from scanner.geometry import rectify_document
from scanner.preprocessing import (
    ByteImage, gaussian_blur, resize_for_processing, restore_coordinates, to_uint8,
)

LOGGER = logging.getLogger("scanner")


def save_image(path: Path, image: ByteImage) -> None:
    """Create parent directories and explicitly report image encoding failures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def save_contact_sheet(images: dict[str, ByteImage], path: Path) -> None:
    """Optional headless Matplotlib visualization; individual images always save."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 4, figsize=(16, 10))
    for axis, (title, image) in zip(axes.flat, images.items()):
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3
                    else image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title.replace("_", " "))
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def run_scan(input_path: Path, output_path: Path, debug: bool = False,
             max_size: int = 1000) -> dict:
    """Save each completed stage, then return a reproducible numerical report."""
    intermediate_dir = output_path.parent / f"{output_path.stem}_intermediates"
    if input_path.resolve() == output_path.resolve() or input_path.resolve().is_relative_to(
        intermediate_dir.resolve()
    ):
        raise ValueError("Input must not be the output or inside its intermediate directory.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {input_path}")
    original = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError(f"OpenCV could not decode the input image: {input_path}")
    resized, scale_xy = resize_for_processing(original, max_size)
    images: dict[str, ByteImage] = {"01_original": original}

    def record(name: str, image: ByteImage) -> None:
        images[name] = image
        save_image(intermediate_dir / f"{name}.png", image)

    record("01_original", original)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    record("02_grayscale", gray)
    blurred = gaussian_blur(gray)
    record("03_blurred", to_uint8(blurred))
    gx, gy, magnitude = sobel_gradients(blurred)
    metrics = compare_sobel(blurred, gx, gy)
    LOGGER.info("Manual vs cv2.Sobel: %s", json.dumps(metrics))
    record("04_sobel_magnitude", magnitude_visualization(magnitude))
    edges = canny_edges(blurred)
    record("05_canny_edges", edges)
    candidate, candidate_count = find_document(edges)
    original_corners = restore_coordinates(candidate.corners, scale_xy)
    overlay = original.copy()
    cv2.polylines(overlay, [np.rint(original_corners).astype(np.int32)], True,
                  (0, 200, 0), 4, cv2.LINE_AA)
    for label, point in zip(("TL", "TR", "BR", "BL"), original_corners):
        position = tuple(int(value) for value in np.rint(point))
        cv2.circle(overlay, position, 7, (0, 0, 255), -1)
        cv2.putText(overlay, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 0, 0), 2, cv2.LINE_AA)
    record("06_detected_quadrilateral", overlay)
    corrected, homography = rectify_document(original, original_corners)
    record("07_corrected_document", corrected)
    save_image(output_path, corrected)
    report = {
        "input": str(input_path), "output": str(output_path),
        "original_size_wh": list(original.shape[1::-1]),
        "processing_size_wh": list(resized.shape[1::-1]),
        "scale_xy": scale_xy.tolist(),
        "coordinate_mapping": "(processed + 0.5) * scale_xy - 0.5",
        "corners_original_tl_tr_br_bl": original_corners.tolist(),
        "candidate_count": candidate_count, "selected_score": candidate.score,
        "selected_area_fraction": candidate.area_fraction,
        "selected_rectangularity": candidate.rectangularity,
        "selected_angle_quality": candidate.angle_quality,
        "selected_edge_support": candidate.edge_support,
        "sobel_comparison": metrics, "homography": homography.tolist(),
        "output_size_wh": list(corrected.shape[1::-1]),
        "gaussian": {"size": 5, "sigma": 1.4, "border": "REFLECT_101"},
        "canny": {"low": 50, "high": 150, "aperture": 3, "L2gradient": True},
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__},
    }
    (intermediate_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if debug:
        save_contact_sheet(images, intermediate_dir / "contact_sheet.png")
    LOGGER.info("Saved scan: %s (%dx%d); candidates=%d, score=%.3f",
                output_path, corrected.shape[1], corrected.shape[0],
                candidate_count, candidate.score)
    LOGGER.info("Intermediate images and report: %s", intermediate_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Photograph of a document")
    parser.add_argument("--output", type=Path, required=True, help="Corrected scan image")
    parser.add_argument("--debug", action="store_true", help="Also save a contact sheet")
    parser.add_argument("--max-size", type=int, default=1000,
                        help="Maximum processing dimension (default: 1000)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(levelname)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    try:
        run_scan(args.input, args.output, args.debug, args.max_size)
    except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
        LOGGER.error("%s", error)
        LOGGER.error("Run failed; no successful scan is reported. Any pre-existing "
                     "outputs are unchanged unless this run already wrote that stage.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
