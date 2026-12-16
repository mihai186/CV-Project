import unittest

import cv2
import numpy as np

from scanner.edges import canny_edges, compare_sobel, sobel_gradients
from scanner.preprocessing import convolve2d, gaussian_blur, gaussian_kernel


class FilteringTests(unittest.TestCase):
    def test_constant_has_zero_gradient_including_borders(self):
        gx, gy, magnitude = sobel_gradients(np.full((11, 13), 70, dtype=np.uint8))
        for result in (gx, gy, magnitude):
            np.testing.assert_array_equal(result, 0)

    def test_ramps_have_correct_sign_scale_and_border(self):
        ramp = np.tile(np.arange(13, dtype=np.float64), (11, 1))
        gx, gy, _ = sobel_gradients(ramp)
        np.testing.assert_allclose(gx[:, 1:-1], 8)
        np.testing.assert_allclose(gx[:, [0, -1]], 0)
        np.testing.assert_allclose(gy, 0)
        gx, gy, _ = sobel_gradients(ramp.T)
        np.testing.assert_allclose(gx, 0)
        np.testing.assert_allclose(gy[1:-1], 8)

    def test_step_retains_negative_derivatives_without_uint8_wrap(self):
        image = np.zeros((9, 12), dtype=np.uint8)
        image[:, :6] = 255
        gx, gy, magnitude = sobel_gradients(image)
        np.testing.assert_allclose(gx[:, 5:7], -1020)
        np.testing.assert_allclose(gy, 0)
        np.testing.assert_allclose(magnitude[:, 5:7], 1020)

    def test_random_and_impulse_match_opencv_including_border(self):
        random = np.random.default_rng(9).uniform(0, 255, (23, 31))
        impulse = np.zeros((13, 17))
        impulse[0, 0] = 255
        impulse[6, 8] = 128
        for image in (random, impulse):
            with self.subTest(shape=image.shape):
                gx, gy, _ = sobel_gradients(image)
                metrics = compare_sobel(image, gx, gy)
                self.assertLess(metrics["component_rmse"], 1e-12)
                self.assertLess(metrics["component_max_abs_error"], 1e-12)

    def test_gaussian_matches_reference_with_same_sampled_kernel(self):
        image = np.random.default_rng(3).uniform(0, 255, (19, 27))
        expected = cv2.filter2D(image, cv2.CV_64F, gaussian_kernel(),
                                borderType=cv2.BORDER_REFLECT_101)
        np.testing.assert_allclose(gaussian_blur(image), expected, atol=1e-12)
        np.testing.assert_allclose(gaussian_blur(np.full((9, 9), 73)), 73)

    def test_true_convolution_flips_asymmetric_kernel(self):
        image = np.tile(np.arange(7, dtype=float), (5, 1))
        result = convolve2d(image, np.array([[1, 0, -1]]))
        np.testing.assert_allclose(result[:, 1:-1], 2)

    def test_invalid_filter_and_threshold_parameters(self):
        with self.assertRaises(ValueError):
            gaussian_kernel(4)
        with self.assertRaises(ValueError):
            gaussian_kernel(sigma=0)
        with self.assertRaises(ValueError):
            convolve2d(np.ones((4, 4)), np.ones((2, 2)))
        with self.assertRaises(ValueError):
            canny_edges(np.zeros((10, 10)), 150, 50)


if __name__ == "__main__":
    unittest.main()
