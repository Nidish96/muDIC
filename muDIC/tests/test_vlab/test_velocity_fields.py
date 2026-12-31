from functools import partial
from unittest import TestCase, mock

import matplotlib.pyplot as plt
import numpy as np

import muDIC as dic
from muDIC import vlab
from muDIC.vlab import deformation_fields as fields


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
            moved = vlab.integrate_velocity(self.xs, self.ys, harmonic, t=3., n_steps=n_steps)
            self.assertGreater(np.max(np.abs(moved[0] - self.xs)), 1.)
            xs, ys = vlab.integrate_velocity(*moved, vFunc=harmonic, t=-3., n_steps=n_steps)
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
        self.assertRaises(ValueError, vlab.integrate_velocity, self.xs, self.ys, fields.linear_x)
        # Reaches infinity within the duration
        self.assertRaises(ValueError, vlab.integrate_velocity, self.xs, self.ys, lambda x, y: (x ** 2., 0. * y))
        self.assertRaises(ValueError, vlab.integrate_velocity, self.xs, self.ys, spin, n_steps=0)

    def test_velocity_from_grid(self):
        # Non-square grid, evaluated at points between the pixels
        xs, ys = np.meshgrid(np.arange(100), np.arange(90))
        correct = vlab.displacement_from_velocity(self.xs + 0.3, self.ys + 0.6, harmonic)
        for order, n_steps, tol in ((1, 4, 2e-2), (3, None, 1e-3)):
            velocity = vlab.velocity_from_grid(*harmonic(xs, ys), order=order)
            result = vlab.displacement_from_velocity(self.xs + 0.3, self.ys + 0.6, velocity, n_steps=n_steps)
            np.testing.assert_allclose(result, correct, atol=tol)
        # The border values are used outside
        v_x, _ = vlab.velocity_from_grid(xs, ys)(np.array([-5., 200.]), np.array([3., 3.]))
        np.testing.assert_allclose(v_x, [0., 99.])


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

        u = vlab.displacement_from_velocity(coords[0], coords[1], vlab.velocity_from_grid(*v, order=3))
        self.assertGreater(np.max(u[0]), 1.)
        np.testing.assert_allclose(results.disp()[0, :, :, :, 1], u, atol=2e-2)


class TestMaterialDisplacement(TestCase):
    def setUp(self):
        plt.switch_backend("Agg")
        self.image = np.random.random_sample((90, 120))
        self.velocity = harmonic(*np.meshgrid(np.arange(120.), np.arange(90.)))

    def tearDown(self):
        plt.close("all")

    def assert_displacements(self, xs, ys, u_x, u_y):
        correct = vlab.displacement_from_velocity(xs, ys, harmonic)
        np.testing.assert_allclose((u_x, u_y), correct, atol=2e-2)

    def test_given_corners(self):
        result = vlab.material_displacement(self.image, *self.velocity, Xc1=20, Xc2=100, Yc1=30, Yc2=60,
                                            n_elx=8, n_ely=3, GUI=False)
        np.testing.assert_allclose(result[0], np.tile(np.arange(20, 101, 10), (4, 1)))
        np.testing.assert_allclose(result[1], np.tile(np.arange(30, 61, 10)[:, np.newaxis], (1, 9)))
        self.assert_displacements(*result)

    def test_gui(self):
        def use_window(block):
            fig = plt.gcf()
            axes = fig.axes[0]
            # The initial grid is shown
            self.assertEqual(len(axes.lines[0].get_xdata()), 9)
            # Drag a rectangle, refine by one row and remove more columns than there are
            events = []
            for name, point in (("button_press_event", (30, 20)), ("motion_notify_event", (90, 70)),
                                ("button_release_event", (90, 70))):
                x, y = axes.transData.transform(point)
                events.append(MouseEvent(name, fig.canvas, x, y, button=1))
            events += [KeyEvent("key_press_event", fig.canvas, key) for key in ("w", "d", "d", "d", "right")]
            for event in events:
                fig.canvas.callbacks.process(event.name, event)

        from matplotlib.backend_bases import KeyEvent, MouseEvent
        font_size = plt.rcParams["font.size"]
        plt.ion()
        try:
            with mock.patch.object(plt, "show", use_window):
                result = vlab.material_displacement(self.image, *self.velocity, n_elx=2, n_ely=2)
            self.assertTrue(plt.isinteractive())
        finally:
            plt.ioff()
        self.assertEqual(plt.rcParams["font.size"], font_size)

        xs, ys = result[:2]
        self.assertEqual(xs.shape, (4, 2))
        np.testing.assert_allclose((xs.min(), xs.max(), ys.min(), ys.max()), (31, 91, 20, 70), atol=0.5)
        self.assert_displacements(*result)

    def test_shapes_have_to_match(self):
        self.assertRaises(ValueError, vlab.material_displacement, self.image.T, *self.velocity, GUI=False)
