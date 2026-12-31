from unittest import TestCase, mock

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import KeyEvent, MouseEvent

import muDIC as dic
from muDIC import vlab


def shift(xs, ys, frame=1):
    return np.full(xs.shape, 0.3 * frame), np.zeros(ys.shape)


class TestShiftedImages(TestCase):
    @classmethod
    def setUpClass(cls):
        image = vlab.harmonic_speckle((120, 120), n_peaks_x=5)
        cls.images = vlab.imageDeformer_from_uFunc(shift)(image, steps=5)

    def stack(self):
        return dic.image_stack_from_list(list(self.images))

    def run_dic(self, element="spline", **kwargs):
        stack = self.stack()
        mesh = dic.Mesher(deg_e=1, deg_n=1, type=element).mesh(stack, 30., 90., 30., 90., 3, 3, GUI=False)
        return dic.DICAnalysis(dic.DICInput(mesh, stack, **kwargs)).run()

    def assert_shifted(self, results):
        disp = results.xnodesT - results.xnodesT[:, :1]
        np.testing.assert_allclose(disp, np.broadcast_to(0.3 * np.arange(5), disp.shape), atol=5e-3)

    def test_single_precision(self):
        for element in ("spline", "q4"):
            self.assert_shifted(self.run_dic(element, precision="single", maxit=10))

    def test_node_hist(self):
        for element in ("spline", "q4"):
            base = self.run_dic(element)
            hist = np.array([base.xnodesT, base.ynodesT])
            self.assert_shifted(self.run_dic(element, node_hist=hist, ref_update_frames=[3]))
            # The initial conditions have to be used for all frames
            restarted = self.run_dic(element, node_hist=list(hist), maxit=1)
            np.testing.assert_allclose(restarted.xnodesT, base.xnodesT, atol=1e-4)

    def test_reference_update_on_no_convergence(self):
        # One frame fails at first, and should then be solved with a new reference from the previous frame
        from muDIC.solver import correlate as module
        for element, name, gen_name in (("spline", "correlate_img_to_ref_spline", "generate_reference"),
                                        ("q4", "correlate_img_to_ref_q4", "generate_reference_Q4")):
            correlator = getattr(module, name)
            calls = []

            def failing_once(node_pos, img, ref, settings):
                calls.append(1)
                if len(calls) == 3:
                    return node_pos + 10., None, False
                return correlator(node_pos, img, ref, settings)

            with mock.patch.object(module, name, failing_once), \
                    mock.patch.object(module, gen_name, wraps=getattr(module, gen_name)) as gen_ref:
                self.assert_shifted(self.run_dic(element, noconvergence="update"))
            self.assertEqual([call[1]["image_id"] for call in gen_ref.call_args_list], [0, 2])

    def test_residual_frames(self):
        results = self.run_dic(store_internals=True, ref_update_frames=[3])
        fields = dic.Fields(results)
        np.testing.assert_array_equal(fields.residual(0), 0.)
        for frame in range(1, 5):
            residual = fields.residual(frame)
            self.assertLess(residual.max(), 1e-2)
            self.assertEqual(residual.shape, fields.elm_coords(frame)[0].shape)
        np.testing.assert_array_equal(fields.residual(-1), fields.residual(4))
        self.assertRaises(IndexError, fields.residual, 5)

        viz = dic.Visualizer(fields)
        for field in ("residual", "F"):
            with mock.patch.object(plt, "show"):
                viz.show(field=field, frame=2)
            self.assertTrue(plt.gca().collections or plt.gcf().axes)
            plt.close("all")

    def test_mesh(self):
        mesh = dic.Mesher(deg_e=1, deg_n=3, type="spline").mesh(self.stack(), 30, 90., 20., 80, 6, 6, GUI=False)
        mesh.scale_mesh_x(0.5)
        mesh.scale_mesh_y(1.)
        self.assertEqual((mesh.Xc1, mesh.Xc2, mesh.Yc1, mesh.Yc2), (45., 75., 20., 80.))
        mesh.single_element_mesh()
        self.assertEqual((mesh.element_def.n_nodes_e, mesh.element_def.n_nodes_n), (2, 4))
        self.assertRaises(ValueError, mesh.element_def.set_n_nodes, (4, 2))

    def test_mesher_gui(self):
        def use_window(block):
            fig = plt.gcf()
            axes = fig.axes[0]
            # The initial mesh is shown
            self.assertEqual(len(axes.lines[0].get_xdata()), 9)
            # Drag a rectangle, add one row and remove more columns than there are
            for name, point in (("button_press_event", (30, 20)), ("motion_notify_event", (90, 70)),
                                ("button_release_event", (90, 70))):
                x, y = axes.transData.transform(point)
                fig.canvas.callbacks.process(name, MouseEvent(name, fig.canvas, x, y, button=1))
            for key in ("w", "d", "d", "d", "right"):
                fig.canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", fig.canvas, key))

        plt.switch_backend("Agg")
        font_size = plt.rcParams["font.size"]
        plt.ion()
        try:
            with mock.patch.object(plt, "show", use_window):
                mesh = dic.Mesher().mesh(self.stack(), 10., 100., 10., 100., 2, 2)
            self.assertTrue(plt.isinteractive())
        finally:
            plt.ioff()
            plt.close("all")
        self.assertEqual(plt.rcParams["font.size"], font_size)
        self.assertEqual((mesh.n_elx, mesh.n_ely, mesh.n_nodes), (1, 3, 8))
        np.testing.assert_allclose((mesh.Xc1, mesh.Xc2, mesh.Yc1, mesh.Yc2), (31, 91, 20, 70), atol=0.5)


class TestUtilities(TestCase):
    def test_non_square_images(self):
        self.assertEqual(vlab.harmonic_speckle((40, 60)).shape, (40, 60))
        xs, ys = dic.utils.image_coordinates(np.zeros((40, 60)))
        self.assertEqual((xs.shape, xs.max(), ys.max()), ((40, 60), 59, 39))
        with mock.patch("muDIC.vlab.speckle.pnoise2", lambda x, y, octaves: x + y):
            self.assertEqual(vlab.perlin_noise_speckle((10, 14)).shape, (10, 14))

    def test_invalid_input(self):
        self.assertRaises(ValueError, vlab.noise_injector, "unknown")
        stack = dic.image_stack_from_list([np.zeros((3, 3))] * 4)
        stack.skip_images([])
        self.assertRaises(ValueError, stack.skip_images, [4])
        self.assertEqual(len(stack), 4)
