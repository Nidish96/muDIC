from functools import partial
from unittest import TestCase

import numpy as np

from muDIC import vlab
from muDIC.vlab import deformation_fields as fields
from muDIC.vlab.image_deformer import inverse, map_coords_by_defgrad


class TestInverse(TestCase):
    def setUp(self):
        self.xs, self.ys = np.meshgrid(np.arange(120), np.arange(90))

    def assert_inverted(self, function, frame=1, tol=1e-6):
        X, Y = inverse(self.xs, self.ys, function, frame=frame)
        self.assertEqual(X.shape, self.xs.shape)
        u_x, u_y = function(X, Y, frame=frame)
        self.assertLess(np.max(np.abs(X + u_x - self.xs)), tol)
        self.assertLess(np.max(np.abs(Y + u_y - self.ys)), tol)
        return X, Y

    def test_uncoupled_fields(self):
        for function in (fields.harmonic_x, fields.harmonic_y):
            self.assert_inverted(function, frame=3)

    def test_linear_fields_are_centered_on_the_image(self):
        for slope in (0.01, 0.5, 2.0):
            X, _ = self.assert_inverted(partial(fields.linear_x, slope=slope))
            _, Y = self.assert_inverted(partial(fields.linear_y, slope=slope))
            np.testing.assert_allclose(X, 59.5 + (self.xs - 59.5) / (1. + slope), atol=1e-6)
            np.testing.assert_allclose(Y, 44.5 + (self.ys - 44.5) / (1. + slope), atol=1e-6)

    def test_coupled_harmonic(self):
        self.assert_inverted(partial(fields.harmonic_bilat, ampx=3., ampy=2.))

    def test_rotation_is_exact(self):
        # Large rotations included: The image should not be scaled
        for theta in (0.1, 0.5, np.pi / 2., 2.5, np.pi):
            X, Y = self.assert_inverted(partial(fields.rigid_rotation, theta=theta, Cx=60, Cy=45))
            x, y = self.xs - 60, self.ys - 45
            np.testing.assert_allclose(X, 60 + np.cos(theta) * x + np.sin(theta) * y, atol=1e-6)
            np.testing.assert_allclose(Y, 45 - np.sin(theta) * x + np.cos(theta) * y, atol=1e-6)

    def test_folding_field_raises(self):
        def collapse(xs, ys, frame=1):
            return -xs, -ys

        self.assertRaises(ValueError, inverse, self.xs, self.ys, collapse)

    def test_rotation_matches_defgrad(self):
        theta = 0.1
        F = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        image = vlab.harmonic_speckle((100, 100), n_peaks_x=5)
        by_F = vlab.imageDeformer_from_defGrad(F)(image, steps=4)
        by_u = vlab.imageDeformer_from_uFunc(fields.rigid_rotation, theta=theta, Cx=49.5, Cy=49.5)(image, steps=4)
        np.testing.assert_allclose(by_F, by_u, atol=1e-5)


class TestDefgradMapping(TestCase):
    def test_center_is_fixed_for_repeated_mapping(self):
        xs, ys = np.meshgrid(np.arange(101.), np.arange(51.))
        for _ in range(5):
            xs, ys = map_coords_by_defgrad(xs, ys, np.array([[1.1, 0.05], [0., 0.95]]))
        self.assertAlmostEqual(xs[25, 50], 50.)
        self.assertAlmostEqual(ys[25, 50], 25.)
