import itertools
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scanner.geometry import order_corners, rectify_document
from scanner.preprocessing import resize_for_processing, restore_coordinates


class GeometryTests(unittest.TestCase):
    def test_all_permutations_order_consistently(self):
        expected = np.array([[30, 20], [220, 40], [250, 210], [10, 190]], dtype=float)
        for permutation in itertools.permutations(expected):
            np.testing.assert_array_equal(order_corners(np.array(permutation)), expected)

    def test_diamond_ties_keep_four_distinct_vertices(self):
        diamond = np.array([[50, 0], [100, 50], [50, 100], [0, 50]], dtype=float)
        np.testing.assert_array_equal(order_corners(diamond[[2, 0, 3, 1]]), diamond)

    def test_invalid_geometry_is_rejected(self):
        invalid = (
            [[0, 0], [0, 0], [10, 10], [0, 10]],
            [[0, 0], [10, 0], [20, 0], [30, 0]],
            [[0, 0], [20, 0], [2, 2], [0, 20]],
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            [[0, 0], [10, 0], [10, float("nan")], [0, 10]],
        )
        for points in invalid:
            with self.subTest(points=points), self.assertRaises(ValueError):
                order_corners(np.array(points))

    def test_known_quadrilateral_homography_and_image_content(self):
        page = np.full((240, 180, 3), 235, dtype=np.uint8)
        colors = ((0, 0, 220), (0, 180, 0), (210, 0, 0), (0, 180, 180))
        source = np.array([[0, 0], [179, 0], [179, 239], [0, 239]], dtype=np.float32)
        markers = np.array([[20, 20], [159, 20], [159, 219], [20, 219]], dtype=float)
        for point, color in zip(markers, colors):
            cv2.circle(page, tuple(point.astype(int)), 10, color, -1)
        quad = np.array([[70, 35], [290, 60], [320, 340], [40, 320]], dtype=np.float32)
        forward = cv2.getPerspectiveTransform(source, quad)
        photograph = cv2.warpPerspective(page, forward, (370, 390))
        scan, homography = rectify_document(photograph, quad[[2, 0, 3, 1]])
        height, width = scan.shape[:2]
        mapped = cv2.perspectiveTransform(quad[None].astype(np.float64), homography)[0]
        expected = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        np.testing.assert_allclose(mapped, expected, atol=1e-5)
        for marker, color in zip(markers, colors):
            x = round(marker[0] / 179 * (width - 1))
            y = round(marker[1] / 239 * (height - 1))
            np.testing.assert_allclose(scan[y, x], color, atol=3)

    def test_exact_xy_scaling_with_resize_rounding(self):
        original = np.zeros((777, 1301, 3), dtype=np.uint8)
        resized, scale = resize_for_processing(original, 1000)
        self.assertEqual(resized.shape[:2], (597, 1000))
        np.testing.assert_allclose(scale, [1301 / 1000, 777 / 597])
        points = np.array([[123.4, 256.7], [908.0, 700.0]])
        processed = (points + 0.5) / scale - 0.5
        np.testing.assert_allclose(restore_coordinates(processed, scale), points)

    def test_unreasonable_warp_allocation_is_rejected(self):
        with self.assertRaises(ValueError):
            rectify_document(np.zeros((32, 32, 3), dtype=np.uint8),
                             np.array([[0, 0], [20000, 0], [20000, 10], [0, 10]]))

    def test_invalid_homography_is_rejected_before_warp(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        corners = np.array([[10, 10], [90, 10], [90, 90], [10, 90]])
        for matrix in (np.zeros((3, 3)), np.full((3, 3), np.nan)):
            with self.subTest(matrix=matrix), patch(
                "scanner.geometry.cv2.getPerspectiveTransform", return_value=matrix
            ), patch("scanner.geometry.cv2.warpPerspective") as warp:
                with self.assertRaisesRegex(ValueError, "singular or non-finite"):
                    rectify_document(image, corners)
                warp.assert_not_called()


if __name__ == "__main__":
    unittest.main()
