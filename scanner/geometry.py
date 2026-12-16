"""Corner validation/ordering and OpenCV four-point projective rectification."""

import cv2
import numpy as np
from numpy.typing import NDArray

from scanner.preprocessing import ByteImage, FloatImage


def order_corners(points: NDArray) -> FloatImage:
    """Return TL, TR, BR, BL in image coordinates, independent of input order.

    Sort cyclically, then start with the minimum x+y (ties: topmost, leftmost).
    This avoids the duplicate-corner problem of independent sum/difference
    argmins. 'Top-left' is a geometric convention, not text orientation.
    """
    corners = np.asarray(points, dtype=np.float64)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Exactly four finite (x, y) corners are required.")
    if len(np.unique(corners, axis=0)) != 4:
        raise ValueError("Corners must be distinct.")
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    corners = corners[np.argsort(angles)]
    vectors = np.roll(corners, -1, axis=0) - corners
    next_vectors = np.roll(vectors, -1, axis=0)
    crosses = vectors[:, 0] * next_vectors[:, 1] - vectors[:, 1] * next_vectors[:, 0]
    area = 0.5 * abs(np.sum(corners[:, 0] * np.roll(corners[:, 1], -1)
                           - corners[:, 1] * np.roll(corners[:, 0], -1)))
    if not np.all(crosses > 1e-6) or area < 4 or np.min(
        np.linalg.norm(vectors, axis=1)
    ) < 2:
        raise ValueError("Corners must form a non-tiny, strictly convex quadrilateral.")
    start = np.lexsort((corners[:, 0], corners[:, 1], corners.sum(axis=1)))[0]
    return np.roll(corners, -int(start), axis=0)


def rectify_document(
    image: ByteImage, points: NDArray
) -> tuple[ByteImage, FloatImage]:
    """Warp original-resolution corners to a rectangle; return scan and H.

    Width/height are estimated from the longest opposing edges. Physical paper
    aspect ratio is unknown, so metric dimensions are not recovered.
    """
    corners = order_corners(points)
    tl, tr, br, bl = corners
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    if min(width, height) < 2 or max(width, height) > 12000 or width * height > 40_000_000:
        raise ValueError("Unsafe or degenerate perspective output dimensions.")
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)
    if not np.isfinite(homography).all() or np.linalg.matrix_rank(homography) < 3:
        raise ValueError("Homography is singular or non-finite.")
    homogeneous = np.column_stack((corners, np.ones(4))) @ homography.T
    denominator = homogeneous[:, 2]
    if np.any(np.abs(denominator) < 1e-9) or not (
        np.all(denominator > 0) or np.all(denominator < 0)
    ):
        raise ValueError("Homography crosses the projective horizon.")
    projected = homogeneous[:, :2] / denominator[:, None]
    if np.max(np.linalg.norm(projected - destination, axis=1)) > 0.05:
        raise ValueError("Homography failed corner reprojection validation.")
    corrected = cv2.warpPerspective(image, homography, (width, height),
                                    flags=cv2.INTER_LINEAR)
    return corrected, homography
