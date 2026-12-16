"""Manual Sobel derivatives; explicit OpenCV Canny and Sobel reference calls."""

import cv2
import numpy as np
from numpy.typing import NDArray

from scanner.preprocessing import FloatImage, ByteImage, convolve2d, to_uint8

# These are convolution kernels, i.e. flipped relative to OpenCV's correlation
# masks. Positive gx/gy mean increasing intensity toward the right/bottom.
SOBEL_X = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64)
SOBEL_Y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64)


def sobel_gradients(image: NDArray) -> tuple[FloatImage, FloatImage, FloatImage]:
    """Return signed, unnormalized gx, gy and hypot(gx, gy) in float64."""
    gx = convolve2d(image, SOBEL_X)
    gy = convolve2d(image, SOBEL_Y)
    return gx, gy, np.hypot(gx, gy)


def magnitude_visualization(magnitude: FloatImage) -> ByteImage:
    """Normalize only for display; numerical comparison uses raw derivatives."""
    peak = float(magnitude.max())
    return to_uint8(magnitude * (255.0 / peak)) if peak > 0 else np.zeros(
        magnitude.shape, dtype=np.uint8
    )


def compare_sobel(image: NDArray, gx: FloatImage, gy: FloatImage) -> dict[str, float]:
    """Compare both signed components, including borders, with identical input."""
    source = np.asarray(image, dtype=np.float64)
    reference_x = cv2.Sobel(source, cv2.CV_64F, 1, 0, ksize=3,
                            borderType=cv2.BORDER_REFLECT_101)
    reference_y = cv2.Sobel(source, cv2.CV_64F, 0, 1, ksize=3,
                            borderType=cv2.BORDER_REFLECT_101)
    errors = np.stack((gx - reference_x, gy - reference_y))
    return {
        "component_mae": float(np.mean(np.abs(errors))),
        "component_rmse": float(np.sqrt(np.mean(errors * errors))),
        "component_max_abs_error": float(np.max(np.abs(errors))),
    }


def canny_edges(blurred: NDArray, low: float = 50, high: float = 150) -> ByteImage:
    """Library Canny: Sobel, non-maximum suppression, thresholds, hysteresis.

    OpenCV recomputes 3x3 derivatives from rounded uint8 blurred intensities;
    it does not consume our float64 Sobel arrays. L2gradient selects sqrt(gx²+gy²).
    """
    if not 0 <= low < high:
        raise ValueError("Canny thresholds must satisfy 0 <= low < high.")
    return cv2.Canny(to_uint8(blurred), low, high, apertureSize=3, L2gradient=True)
