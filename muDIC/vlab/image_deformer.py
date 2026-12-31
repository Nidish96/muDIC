import logging
from functools import partial

import numpy as np
import scipy.ndimage as nd

from .velocity_fields import integrate_velocity


def num_diff(xs, ys, func, component=(1, 1)):
    xs_mapped, ys_mapped = func(xs, ys)
    func_vals_x_grad_x = np.gradient(xs_mapped, axis=1)
    func_vals_x_grad_y = np.gradient(xs_mapped, axis=0)

    func_vals_y_grad_x = np.gradient(ys_mapped, axis=1)
    func_vals_y_grad_y = np.gradient(ys_mapped, axis=0)

    if component == (1, 1):
        return func_vals_x_grad_x  # / xs_spacing_x
    if component == (2, 1):
        return func_vals_x_grad_y
    if component == (1, 2):
        return func_vals_y_grad_x
    if component == (2, 2):
        return func_vals_y_grad_y
    else:
        raise ValueError("Incompatible component request")


def inverse(xs, ys, function, tol=1e-6, frame=1):
    """Calculates the inverse of a displacement function

    Returns the arguments corresponding to the function values given.
    For every point, this solves the coupled system:

    X + u_x(X,Y) - x = 0
    Y + u_y(X,Y) - y = 0

    where (x,y) are the coordinates of the displaced material point, having the
    coordinates (X,Y) in its undeformed state.

    Both equations are solved simultaneously by a quasi-Newton scheme: The
    2x2 Jacobian of each point is initiated by finite differences and is then
    kept up to date by Broyden's method. Steps which increase the residual are
    shortened.

    Parameters
    ----------
    xs : 2d-Numpy array
        x-coordinates
    ys : 2d-Numpy array
        y-coordinates
    function : func
        The displacement function, called as function(x, y, frame=frame)
    tol : float
        The tolerance which the results are checked against
    frame : int
        The frame number passed to the displacement function

    Returns
    -------
    X,Y
        The coordinates in the undeformed state

    Raises
    ------
    ValueError
        If the solution is not within the tolerance. This is the case if the
        displacement field folds, as it then has no unique inverse.
    """
    logger = logging.getLogger()

    max_iterations = 60
    max_step_halvings = 8
    jacobian_refresh_interval = 15
    diff_step = 1e-4
    # Iterate a bit further than the tolerance the results are checked against
    target = 1e-2 * tol

    deformed = np.array([np.ravel(xs), np.ravel(ys)], dtype=float)
    if deformed.size == 0:
        return np.zeros(np.shape(xs)), np.zeros(np.shape(ys))

    def residual(coords):
        # Pass copies, as the function is allowed to alter its arguments
        u_x, u_y = function(coords[0].copy(), coords[1].copy(), frame=frame)
        res = coords - deformed
        res[0] += u_x
        res[1] += u_y
        return res

    def jacobian(coords):
        jac = np.empty((2, 2, coords.shape[1]))
        for j in range(2):
            forward, backward = coords.copy(), coords.copy()
            forward[j] += diff_step
            backward[j] -= diff_step
            jac[:, j] = (residual(forward) - residual(backward)) / (2. * diff_step)
        return jac

    def solve(jac, rhs):
        det = jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0]
        # Fall back to a fixed-point step where the Jacobian is singular
        singular = np.abs(det) < 1e-8
        det = np.where(singular, 1., det)
        step = np.array([jac[1, 1] * rhs[0] - jac[0, 1] * rhs[1],
                         jac[0, 0] * rhs[1] - jac[1, 0] * rhs[0]]) / det
        return np.where(singular, rhs, step)

    undeformed = deformed.copy()
    res = residual(undeformed)
    jac = None

    for i in range(max_iterations):
        if np.max(np.abs(res)) <= target:
            break

        if i % jacobian_refresh_interval == 0:
            jac = jacobian(undeformed)

        step = solve(jac, -res)
        res_norm = np.hypot(res[0], res[1])

        for _ in range(max_step_halvings):
            res_new = residual(undeformed + step)
            overshoot = np.hypot(res_new[0], res_new[1]) > np.maximum(res_norm, target)
            if not np.any(overshoot):
                break
            step[:, overshoot] *= 0.5
        else:
            res_new = residual(undeformed + step)

        # Broyden's update of the Jacobian, skipping points that did not move
        step_sq = np.sum(step ** 2., axis=0)
        moved = step_sq > 1e-20
        mismatch = res_new - res - np.einsum('ijn,jn->in', jac, step)
        jac += np.einsum('in,jn->ijn', mismatch, step) * moved / np.where(moved, step_sq, 1.)

        undeformed += step
        res = res_new

    error_x, error_y = np.max(np.abs(res), axis=1)

    # Written such that NaNs are rejected as well
    if not (error_x <= tol and error_y <= tol):
        raise ValueError("The displacement function was not inverted "
                         "successfully")

    logger.info("Largest error in y is: %g" % error_y)
    logger.info("Largest error in x is: %g" % error_x)

    return (np.reshape(undeformed[0], np.shape(xs)),
            np.reshape(undeformed[1], np.shape(ys)))


class ImageDeformer(object):
    def __init__(self, coordinate_mapper, multiplicative, order=4):
        """Image deformer

        Deforms an image according to the settings given at instantiation.


        Parameters
        ----------
        coordinate_mapper : func
            A function taking two coordinates and returns two mapped
            coordinates
        multiplicative : bool
            Whether the coordinate mapping is multiplicative or not. Use True
            for deformation gradients and use False for displacement fields.
        order : int
            The interpolation order used

        Example
        -------
        Make a ImageDeformed which deforms the image according to a
        deformation gradient.
        NOTE: You should rather use the factory imageDeformer_from_defGrad.

        >>> import numpy as np
        >>> from muDIC import vlab
        >>> F = np.array([[1.1,.0], [0., 1.0]], dtype=float)
        >>> coordinate_mapper = vlab.image_deformer.CoordinateMapper(
                                    partial(map_coords_by_defgrad, F=F))
        >>> vlab.image_deformer.ImageDeformer(coordinate_mapper,
                                              multiplicative=True)

        NOTE
        ----
        The image deformed returns a list of deformed images when called,
        the first being undeformed

        """
        self.multiplicative = multiplicative
        self.coodinate_mapper = coordinate_mapper
        self.order = order

    def __call__(self, img, steps=2):
        n, m = np.shape(img)
        def_imgs = []

        xn, yn = np.meshgrid(np.arange(m), np.arange(n))
        xn_mapped, yn_mapped = xn, yn

        for i in range(steps):
            if i == 0:
                Ic = img
            else:
                if self.multiplicative:
                    xn_mapped, yn_mapped = self.coodinate_mapper(xn_mapped,
                                                                 yn_mapped)
                else:
                    xn_mapped, yn_mapped = self.coodinate_mapper(xn, yn,
                                                                 frame=i)

                Ic = nd.map_coordinates(img, np.array([yn_mapped, xn_mapped]),
                                        order=self.order, cval=0)

            def_imgs.append(Ic)

        return def_imgs


def map_coords_by_defgrad(xs, ys, F):
    """Maps coordinates based on a deformation gradient
    NOTE. The coordinates are first centered, implying that a rotation is about
    the middle of the image.

    Parameters
    ----------
    xs : 2d-Numpy array
        X-coordinates
    ys : 2d-Numpy array
        Y-coordinates
    F : 2x2-Numpy array
        The deformation gradient

    Returns
    -------
    xs_new,ys_new
        The mapped coordinates in the same ordering as input
    """
    # Center around x and y
    # The coordinates may already be mapped, and do then not start at zero
    x_mid = float(xs.max() + xs.min()) / 2.
    y_mid = float(ys.max() + ys.min()) / 2.

    xs_centered = xs - x_mid
    ys_centered = ys - y_mid
    coords = np.array([xs_centered, ys_centered])
    F_inv = np.linalg.inv(F)

    coords_new = np.einsum('ij,jnm->inm', F_inv, coords)
    return coords_new[0, :, :] + x_mid, coords_new[1, :, :] + y_mid


def imageDeformer_from_defGrad(F):
    """Makes a ImageDeformer object from a deformation gradient

    Parameters
    ----------
    F : 2x2-ndarray
        The components of the deformation gradient


    Returns
    -------
    imageDeformer
        An ImageDeformer object which deformes images according to F

    Examples
    --------
    First, we define the deformation gradient and then make an
    ImageDeformer object:
        >>> import numpy as np
        >>> from muDIC import vlab
        >>> F = np.array([[1.1,.0], [0., 1.0]], dtype=float)
        >>> image_deformer = vlab.imageDeformer_from_defGrad(F)

    """
    return ImageDeformer(partial(map_coords_by_defgrad, F=F),
                         multiplicative=True)


def imageDeformer_from_uFunc(uFunc, **kwargs):
    """Makes a ImageDeformer object from a displacement function

    Parameters
    ----------
    uFunc : func
        The displacement function

    Returns
    -------
    imageDeformer
        An ImageDeformer object which deformes images according to the
        displacement function

    Examples
    --------
    First, we define the deformation gradient and then make an
    ImageDeformer object:
        >>> from muDIC import vlab
        >>> image_deformer = vlab.imageDeformer_from_uFunc(
                               vlab.deformation_fields.harmonic_x,omega=0.01*np.pi)

    """
    coordinate_generator = partial(uFunc, **kwargs)
    coordinate_mapper_inv = partial(inverse, function=coordinate_generator)
    return ImageDeformer(coordinate_mapper_inv, multiplicative=False)


def imageDeformer_from_vFunc(vFunc, **kwargs):
    """Makes a ImageDeformer object from a stationary velocity function

    In contrast to a displacement function, which is given at the undeformed
    position of the material points, the velocity function is given at fixed
    positions in space (Eulerian). The points move along dx/dt = v(x), where
    one frame corresponds to one unit of time.

    Parameters
    ----------
    vFunc : func
        The velocity function, taking x and y coordinates and returning the
        velocity components in pixels per frame. The displacement fields in
        deformation_fields can be used, but they then describe another motion.
        The center has to be given for linear_x and linear_y.
    kwargs :
        Passed to vFunc. n_steps and tol are passed to integrate_velocity.

    Returns
    -------
    imageDeformer
        An ImageDeformer object which deformes images according to the
        velocity function

    Examples
    --------
        >>> from muDIC import vlab
        >>> image_deformer = vlab.imageDeformer_from_vFunc(
        ...     vlab.deformation_fields.linear_x, slope=0.01, Cx=250)

    """
    # As the field is stationary, every frame applies the same mapping to the
    # coordinates of the previous one.
    return ImageDeformer(partial(integrate_velocity, vFunc=vFunc, t=-1.,
                                 **kwargs), multiplicative=True)
