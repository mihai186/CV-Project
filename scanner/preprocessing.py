"""Manual NumPy convolution and Gaussian smoothing; OpenCV resize/grayscale."""

import cv2
import numpy as np
from numpy.typing import NDArray

FloatImage = NDArray[np.float64]
ByteImage = NDArray[np.uint8]


def convolve2d(image: NDArray, kernel: NDArray) -> FloatImage:
    """True convolution in float64, using REFLECT_101 (no repeated edge pixel).

    NumPy ``reflect`` padding matches OpenCV BORDER_REFLECT_101. Kernel
    flipping distinguishes convolution from the correlation used by cv2.Sobel.
    """
    source = np.asarray(image, dtype=np.float64)
    weights = np.asarray(kernel, dtype=np.float64)
    if source.ndim != 2 or min(source.shape) < 2:
        raise ValueError("Convolution requires a 2-D image at least 2x2.")
    if weights.ndim != 2 or any(size % 2 == 0 for size in weights.shape):
        raise ValueError("Kernel dimensions must be positive and odd.")
    if not np.isfinite(source).all() or not np.isfinite(weights).all():
        raise ValueError("Image and kernel must contain finite values.")
    ry, rx = weights.shape[0] // 2, weights.shape[1] // 2
    padded = np.pad(source, ((ry, ry), (rx, rx)), mode="reflect")
    flipped = weights[::-1, ::-1]
    result = np.zeros_like(source)
    height, width = source.shape
    for row in range(weights.shape[0]):
        for col in range(weights.shape[1]):
            result += flipped[row, col] * padded[row:row + height, col:col + width]
    return result


def gaussian_kernel(size: int = 5, sigma: float = 1.4) -> FloatImage:
    """Sample exp(-(x^2+y^2)/(2*sigma^2)) and normalize to unit sum."""
    if size < 3 or size % 2 == 0 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Gaussian size must be odd and >=3; sigma must be positive.")
    axis = np.arange(size, dtype=np.float64) - size // 2
    x, y = np.meshgrid(axis, axis)
    kernel = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    return kernel / kernel.sum()


def gaussian_blur(image: NDArray, size: int = 5, sigma: float = 1.4) -> FloatImage:
    """Smooth manually; retain floating-point precision until Canny input."""
    return convolve2d(image, gaussian_kernel(size, sigma))


def to_uint8(image: NDArray) -> ByteImage:
    """Round and clip intensities, rather than wrapping negative/large values."""
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def resize_for_processing(
    image: ByteImage, max_size: int = 1000
) -> tuple[ByteImage, FloatImage]:
    """Preserve aspect ratio; return exact original/processed x,y scale ratios."""
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 32:
        raise ValueError("Input must be a BGR image at least 32x32.")
    if max_size < 64:
        raise ValueError("Processing size must be at least 64.")
    height, width = image.shape[:2]
    ratio = min(1.0, max_size / max(height, width))
    new_width, new_height = max(2, round(width * ratio)), max(2, round(height * ratio))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, np.array([width / new_width, height / new_height], dtype=np.float64)


def restore_coordinates(points: NDArray, scale_xy: NDArray) -> FloatImage:
    """Map resized pixel centers back to original pixel centers."""
    return (np.asarray(points, dtype=np.float64) + 0.5) * scale_xy - 0.5
