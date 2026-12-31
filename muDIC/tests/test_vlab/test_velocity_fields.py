from functools import partial
from unittest import TestCase

import numpy as np

import muDIC as dic
from muDIC import vlab
from muDIC.vlab import deformation_fields as fields
from muDIC.vlab.velocity_fields import integrate_velocity


def spin(xs, ys, theta=0.1, Cx=49.5, Cy=49.5):
    return -theta * (ys - Cy), theta * (xs - Cx)


harmonic = partial(fields.harmonic_bilat, ampx=3., ampy=2., omegax=0.06, omegay=0.05)


class TestIntegration(TestCase):
    def setUp(self):
        self.xs, self.ys = np.meshgrid(np.arange(10, 90, 7), np.arange(20, 80, 6))

    def test_analytical_solutions(self):
        u_x, u_y = vlab.displacement_from_velocity(self.xs, self.ys, fields.linear_x, t=2., slope=0.1, Cx=40.)
        np.testing.assert_allclose(u_x, (np.exp(0.2) - 1.) * (self.xs - 40.), atol=1e-5)
        np.testing.assert_allclose(u_y, 0., atol=1e-12)

        x, y = self.xs - 49.5, self.ys - 49.5
        u_x, u_y = vlab.displacement_from_velocity(self.xs, self.ys, spin, theta=0.5)
        np.testing.assert_allclose(u_x, np.cos(0.5) * x - np.sin(0.5) * y - x, atol=1e-5)
        np.testing.assert_allclose(u_y, np.sin(0.5) * x + np.cos(0.5) * y - y, atol=1e-5)

    def test_forward_and_backward_returns_to_start(self):
        for n_steps in (None, 10):
            moved = integrate_velocity(self.xs, self.ys, harmonic, t=3., n_steps=n_steps)
            self.assertGreater(np.max(np.abs(moved[0] - self.xs)), 1.)
            xs, ys = integrate_velocity(*moved, vFunc=harmonic, t=-3., n_steps=n_steps)
            np.testing.assert_allclose(xs, self.xs, atol=1e-4)
            np.testing.assert_allclose(ys, self.ys, atol=1e-4)

    def test_displacement_is_antisymmetric_at_the_moved_points(self):
        u_x, u_y = vlab.displacement_from_velocity(self.xs, self.ys, harmonic)
        w_x, w_y = vlab.displacement_from_velocity(self.xs + u_x, self.ys + u_y,
                                                   lambda x, y: tuple(-v for v in harmonic(x, y)))
        np.testing.assert_allclose(w_x, -u_x, atol=1e-5)
        np.testing.assert_allclose(w_y, -u_y, atol=1e-5)

    def test_invalid_velocities(self):
        # The default center depends on the points which are chosen
        self.assertRaises(ValueError, integrate_velocity, self.xs, self.ys, fields.linear_x)
        # Reaches infinity within the duration
        self.assertRaises(ValueError, integrate_velocity, self.xs, self.ys, lambda x, y: (x ** 2., 0. * y))
        self.assertRaises(ValueError, integrate_velocity, self.xs, self.ys, spin, n_steps=0)

    def test_sampled_velocity(self):
        # Non-square grid, evaluated at points between the pixels
        velocity = harmonic(*np.meshgrid(np.arange(100), np.arange(90)))
        points = self.xs + 0.3, self.ys + 0.6
        np.testing.assert_allclose(vlab.displacement_from_velocity(*points, velocity),
                                   vlab.displacement_from_velocity(*points, harmonic), atol=2e-2)
        self.assertRaises(ValueError, vlab.displacement_from_velocity, *points, (velocity[0], velocity[1].T))

        # The border values are used outside
        ones = np.ones((90, 100))
        u_x, u_y = vlab.displacement_from_velocity(np.array([-5., 200.]), np.array([3., 95.]), (ones, 2. * ones))
        np.testing.assert_allclose((u_x, u_y), [[1., 1.], [2., 2.]])


class TestImages(TestCase):
    def test_rotation_matches_defgrad(self):
        image = vlab.harmonic_speckle((100, 100), n_peaks_x=5)
        F = np.array([[np.cos(0.1), -np.sin(0.1)], [np.sin(0.1), np.cos(0.1)]])
        by_F = vlab.imageDeformer_from_defGrad(F)(image, steps=4)
        by_v = vlab.imageDeformer_from_vFunc(spin)(image, steps=4)
        np.testing.assert_allclose(by_F, by_v, atol=1e-5)

    def test_swapping_images_changes_sign(self):
        image = vlab.harmonic_speckle((80, 120), n_peaks_x=4)
        a, b, v = vlab.image_pair_from_vFunc(image, harmonic)
        b_swap, a_swap, v_swap = vlab.image_pair_from_vFunc(image, harmonic, times=(0.5, -0.5), n_steps=8)
        np.testing.assert_allclose(a, a_swap, atol=1e-5)
        np.testing.assert_allclose(b, b_swap, atol=1e-5)
        np.testing.assert_allclose(v, -np.array(v_swap))
        self.assertEqual(v[0].shape, image.shape)

    def test_dic_measures_the_integrated_displacement(self):
        # Check labels, downsampling and direction of the motion by an independent DIC analysis
        shape = (480, 480)
        velocity = partial(fields.harmonic_bilat, ampx=6., ampy=-4., omegax=np.pi / 480, omegay=np.pi / 480)
        a, b, v = vlab.image_pair_from_vFunc(vlab.harmonic_speckle(shape, n_peaks_x=12), velocity,
                                             downsampler=vlab.Downsampler(image_shape=shape, factor=4))
        self.assertEqual(v[0].shape, (120, 120))

        stack = dic.image_stack_from_list([a, b])
        mesh = dic.Mesher(deg_e=3, deg_n=3, type="spline").mesh(stack, 25., 95., 25., 95., 5, 5, GUI=False)
        results = dic.Fields(dic.DICAnalysis(dic.DICInput(mesh, stack)).run())
        coords = results.coords()[0, :, :, :, 0]

        u = vlab.displacement_from_velocity(coords[0], coords[1], v)
        self.assertGreater(np.max(u[0]), 1.)
        np.testing.assert_allclose(results.disp()[0, :, :, :, 1], u, atol=2e-2)


class TestRandomSmooth(TestCase):
    def setUp(self):
        self.xs, self.ys = np.meshgrid(np.arange(0., 1500., 3.), np.arange(0., 1200., 3.))

    def test_statistics_and_smoothness(self):
        amp, wavelength = 2., 40.
        for u in fields.random_smooth(self.xs, self.ys, seed=1, amp=amp, wavelength=wavelength):
            self.assertAlmostEqual(np.std(u), amp, delta=0.05 * amp)
            for axis in (0, 1):
                self.assertAlmostEqual(np.std(np.gradient(u, 3., axis=axis)), 2.36 * amp / wavelength,
                                       delta=0.1 * 2.36 * amp / wavelength)

    def test_seed_and_position_determine_the_field(self):
        field = partial(fields.random_smooth, amp=2., wavelength=40.)
        u = np.array(field(self.xs, self.ys, seed=1))
        np.testing.assert_array_equal(u, field(self.xs, self.ys, seed=1))
        self.assertGreater(np.std(u - field(self.xs, self.ys, seed=2)), 1.)
        # Components are independent, and points can be evaluated one by one
        self.assertLess(np.abs(np.corrcoef(u[0].ravel(), u[1].ravel())[0, 1]), 0.1)
        np.testing.assert_allclose(np.ravel(field(np.array([30.]), np.array([60.]), seed=1)), u[:, 20, 10])
        self.assertRaises(ValueError, fields.random_smooth, self.xs, self.ys, wavelength=0.)

    def test_uniform_gradient_and_frame(self):
        gradient = [[0.1, 0.2], [0.3, 0.4]]
        u_x, u_y = fields.random_smooth(self.xs, self.ys, amp=0., gradient=gradient, Cx=5., Cy=7., frame=2)
        np.testing.assert_allclose(u_x, 2. * (0.1 * (self.xs - 5.) + 0.2 * (self.ys - 7.)), atol=1e-9)
        np.testing.assert_allclose(u_y, 2. * (0.3 * (self.xs - 5.) + 0.4 * (self.ys - 7.)), atol=1e-9)

    def test_forward_and_backward(self):
        args = dict(seed=3, amp=2., wavelength=40., gradient=[[0.02, 0.01], [-0.01, 0.]])
        xs, ys = self.xs[::20, ::20], self.ys[::20, ::20]
        moved = integrate_velocity(xs, ys, fields.random_smooth, **args)
        returned = integrate_velocity(*moved, vFunc=fields.random_smooth, t=-1., **args)
        np.testing.assert_allclose(returned, (xs, ys), atol=1e-4)
