"""
Tools for motions described by stationary velocity fields.

A stationary velocity field v(x) is given in spatial (Eulerian) coordinates and moves the points along
dx/dt = v(x). Reversing the motion is the same as changing the sign of v.
"""
import numpy as np
import scipy.ndimage as nd

from ..IO.image_stack import image_stack_from_list
from ..mesh.meshUtilities import Mesher


def _rk4_(coords, velocity, t, n_steps):
    dt = float(t) / n_steps
    for _ in range(n_steps):
        k1 = velocity(coords)
        k2 = velocity(coords + 0.5 * dt * k1)
        k3 = velocity(coords + 0.5 * dt * k2)
        k4 = velocity(coords + dt * k3)
        coords = coords + dt / 6. * (k1 + 2. * k2 + 2. * k3 + k4)
    return coords


def _check_pointwise_(velocity, coords):
    # Fields such as linear_x without a given center depend on the whole set of points, and are hence not
    # functions of the position
    v = velocity(coords)
    for i in (0, -1):
        if not np.allclose(velocity(coords[:, [i]])[:, 0], v[:, i], rtol=1e-3, atol=1e-4, equal_nan=True):
            raise ValueError("The velocity at a point has to depend on the coordinates of that point only. "
                             "If linear_x or linear_y is used, the center has to be given by Cx or Cy.")


def integrate_velocity(xs, ys, vFunc, t=1., n_steps=None, tol=1e-6, **kwargs):
    """Move points along a stationary velocity field

    Solves dx/dt = v(x) by a fourth order Runge-Kutta scheme, starting at the given points.
    Use a negative t in order to trace the points backwards.

    Parameters
    ----------
    xs : ndarray
        x-coordinates of the points, of any shape
    ys : ndarray
        y-coordinates of the points
    vFunc : func
        The velocity function, called as ``vFunc(xs, ys, **kwargs)`` with 1d arrays and returning v_x, v_y
    t : float
        The duration of the motion. One unit of time corresponds to one frame.
    n_steps : int, optional
        The number of time steps. If not given, the number of steps is doubled until the estimated error is
        below tol. A fixed, low number is faster, for instance when a sampled field is evaluated repeatedly.
    tol : float
        The accepted error in pixels, used when n_steps is not given
    kwargs :
        Passed to vFunc

    Returns
    -------
    xs_new,ys_new
        The coordinates of the points after the motion

    Raises
    ------
    ValueError
        If the tolerance is not reached, or if the points move to infinity
    """
    max_steps = 2048

    xs, ys = np.broadcast_arrays(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
    shape = xs.shape
    coords = np.array([xs.ravel(), ys.ravel()])

    if n_steps is not None and n_steps < 1:
        raise ValueError("The number of steps has to be at least one")

    if coords.size == 0 or t == 0:
        return coords[0].reshape(shape), coords[1].reshape(shape)

    def velocity(points):
        v = np.empty_like(points)
        # Pass copies, as the function is allowed to alter its arguments
        v[0], v[1] = vFunc(points[0].copy(), points[1].copy(), **kwargs)
        return v

    _check_pointwise_(velocity, coords)

    # Too long time steps can overflow, which is handled by checking the results
    with np.errstate(over="ignore", invalid="ignore"):
        if n_steps is not None:
            result = _rk4_(coords, velocity, t, n_steps)
            converged = np.all(np.isfinite(result))
        else:
            steps = max(1, int(np.ceil(abs(t))))
            result = _rk4_(coords, velocity, t, steps)
            converged = False
            while not converged and steps < max_steps:
                steps *= 2
                previous, result = result, _rk4_(coords, velocity, t, steps)
                # Richardson's error estimate for a fourth order scheme. False if there are NaNs.
                converged = np.max(np.abs(result - previous)) / 15. <= tol

    if not converged:
        raise ValueError("The velocity field was not integrated successfully")

    return result[0].reshape(shape), result[1].reshape(shape)


def displacement_from_velocity(xs, ys, vFunc, t=1., n_steps=None, tol=1e-6, **kwargs):
    """Material displacement of selected points from a stationary velocity field

    The displacements are Lagrangian, i.e. they belong to the material points which are located at (xs, ys)
    before the motion.

    Parameters
    ----------
    xs : ndarray
        x-coordinates of the material points, of any shape
    ys : ndarray
        y-coordinates of the material points
    vFunc : func
        The velocity function. Use velocity_from_grid if the velocities are known on a pixel grid.
    t : float
        The duration of the motion
    n_steps : int, optional
        The number of time steps, see integrate_velocity
    tol : float
        The accepted error in pixels, used when n_steps is not given
    kwargs :
        Passed to vFunc

    Returns
    -------
    u_x,u_y
        The displacement components, having the same shape as the coordinates

    Examples
    --------
        >>> import numpy as np
        >>> from muDIC import vlab
        >>> xs, ys = np.meshgrid(np.arange(50, 450, 10), np.arange(50, 450, 10))
        >>> u_x, u_y = vlab.displacement_from_velocity(xs, ys, vlab.deformation_fields.linear_x,
        ...                                            slope=0.01, Cx=250)
    """
    xs_new, ys_new = integrate_velocity(xs, ys, vFunc, t=t, n_steps=n_steps, tol=tol, **kwargs)
    return xs_new - xs, ys_new - ys


def velocity_from_grid(v_x, v_y, order=1):
    """Makes a velocity function from velocities sampled at the pixels of an image

    This can for instance be used on velocity fields predicted by a neural network.
    Outside the grid, the velocity at the closest point on the border is used.

    Parameters
    ----------
    v_x : 2d-Numpy array
        The velocity along x, where v_x[i,j] is the value at x=j and y=i
    v_y : 2d-Numpy array
        The velocity along y
    order : int
        The order of the spline interpolation

    Returns
    -------
    vFunc : func
        A function taking x and y coordinates and returning v_x, v_y

    Notes
    -----
    Linear interpolation is not smooth, and a strict tolerance can require many time steps. Consider using
    a fixed n_steps or order=3.
    """
    v_x, v_y = np.asarray(v_x, dtype=float), np.asarray(v_y, dtype=float)
    if v_x.ndim != 2 or v_x.shape != v_y.shape:
        raise ValueError("The velocity components have to be 2D arrays of the same shape")

    n, m = v_x.shape
    if order > 1:
        v_x, v_y = (nd.spline_filter(v, order=order, mode="mirror") for v in (v_x, v_y))

    def vFunc(xs, ys):
        coords = np.array([np.clip(ys, 0, n - 1), np.clip(xs, 0, m - 1)])
        return tuple(nd.map_coordinates(v, coords, order=order, mode="mirror", prefilter=False)
                     for v in (v_x, v_y))

    return vFunc


def material_displacement(image, v_x, v_y, Xc1=None, Xc2=None, Yc1=None, Yc2=None, n_elx=10, n_ely=10, GUI=True,
                          n_steps=4, order=1):
    """Material displacement of a grid of points selected on the reference image

    The grid is made by the Mesher and is selected in the same way as the mesh of a DIC analysis: Either by
    using its GUI, or by giving the corners. The grid points are the nodes of the mesh.

    Parameters
    ----------
    image : 2d-Numpy array
        The reference image. It is used for selecting the points only.
    v_x : 2d-Numpy array
        The velocity along x at the pixels of the reference image, in pixels. The velocity field is the one
        which moves the reference image onto the other image in one unit of time.
    v_y : 2d-Numpy array
        The velocity along y
    Xc1, Xc2, Yc1, Yc2 : float, optional
        The corners of the grid. By default, a margin of 10% of the image is used on every side.
    n_elx : int
        Number of elements along x, giving n_elx + 1 points
    n_ely : int
        Number of elements along y, giving n_ely + 1 points
    GUI : bool
        Whether the grid can be moved and refined in the GUI. The corners are then the initial ones.
    n_steps : int, optional
        The number of time steps, see integrate_velocity
    order : int
        The order of the spline interpolation of the velocity field

    Returns
    -------
    xs, ys, u_x, u_y
        The coordinates of the points in the reference image and their displacements, as arrays of the shape
        (number of points along y, number of points along x)

    Examples
    --------
        >>> xs, ys, u_x, u_y = vlab.material_displacement(image, v_x, v_y)
        >>> xs, ys, u_x, u_y = vlab.material_displacement(image, v_x, v_y, Xc1=50, Xc2=450, Yc1=50, Yc2=450,
        ...                                               n_elx=20, n_ely=20, GUI=False)
    """
    if np.ndim(image) != 2 or np.shape(v_x) != np.shape(image):
        raise ValueError("The image and the velocity components have to be 2D arrays of the same shape")
    velocity = velocity_from_grid(v_x, v_y, order=order)

    n, m = np.shape(image)
    defaults = (0.1 * (m - 1), 0.9 * (m - 1), 0.1 * (n - 1), 0.9 * (n - 1))
    corners = [default if corner is None else corner for corner, default in zip((Xc1, Xc2, Yc1, Yc2), defaults)]

    mesh = Mesher(type="q4").mesh(image_stack_from_list([np.asarray(image)]), *corners, n_elx=n_elx, n_ely=n_ely,
                                  GUI=GUI)

    # The nodes are sorted along y and then along x. The GUI can have changed their number.
    shape = (mesh.n_ely + 1, mesh.n_elx + 1)
    xs, ys = mesh.xnodes.reshape(shape), mesh.ynodes.reshape(shape)

    u_x, u_y = displacement_from_velocity(xs, ys, velocity, n_steps=n_steps)
    return xs, ys, u_x, u_y


def image_pair_from_vFunc(speckle_image, vFunc, downsampler=None, noise_injector=None, times=(-0.5, 0.5),
                          order=4, n_steps=None, tol=1e-6, **kwargs):
    """Makes a pair of images and the velocity field which moves the first onto the second

    The images show the speckle at the two given times. The velocity field is evaluated at the pixels of the
    returned images, has the unit pixels of the returned images, and moves the first image onto the second in
    one unit of time. Swapping the images hence corresponds to changing the sign of the velocity field.

    Parameters
    ----------
    speckle_image : 2d-Numpy array
        The speckle image, which is the image at time zero
    vFunc : func
        The velocity function, given in the coordinates and pixels of speckle_image
    downsampler : Downsampler, optional
        Downsamples the images, and the velocity field accordingly
    noise_injector : func, optional
        Adds noise to each of the images
    times : tuple
        The time of the first and the second image. By default, both images are deformed by the same amount in
        opposite directions, such that none of them is free from interpolation.
    order : int
        The interpolation order used for deforming the image
    n_steps : int, optional
        The number of time steps, see integrate_velocity
    tol : float
        The accepted error in pixels, used when n_steps is not given
    kwargs :
        Passed to vFunc

    Returns
    -------
    image_a, image_b, (v_x, v_y)

    Examples
    --------
        >>> from muDIC import vlab
        >>> speckle = vlab.rosta_speckle((1000, 1000))
        >>> downsampler = vlab.Downsampler(image_shape=(1000, 1000), factor=4, fill=0.8)
        >>> image_a, image_b, (v_x, v_y) = vlab.image_pair_from_vFunc(
        ...     speckle, vlab.deformation_fields.harmonic_bilat, downsampler=downsampler,
        ...     noise_injector=vlab.noise_injector("gaussian", sigma=0.02),
        ...     ampx=4., ampy=2., omegax=0.01, omegay=0.01)
    """
    n, m = np.shape(speckle_image)
    xs, ys = np.meshgrid(np.arange(m), np.arange(n))

    images = []
    for t in times:
        # The material found at a pixel at time t is traced back to time zero
        xs_mapped, ys_mapped = integrate_velocity(xs, ys, vFunc, t=-t, n_steps=n_steps, tol=tol, **kwargs)
        image = nd.map_coordinates(speckle_image, np.array([ys_mapped, xs_mapped]), order=order, cval=0)
        if downsampler is not None:
            image = downsampler(image)
        if noise_injector is not None:
            image = noise_injector(image)
        images.append(image)

    # Pixel centers of the downsampled image, given in the coordinates of the speckle image
    factor = 1 if downsampler is None else downsampler.factor
    xs_label, ys_label = np.meshgrid((np.arange(m // factor) + 0.5) * factor - 0.5,
                                     (np.arange(n // factor) + 0.5) * factor - 0.5)
    v_x, v_y = vFunc(xs_label, ys_label, **kwargs)
    scale = float(times[1] - times[0]) / factor

    return images[0], images[1], tuple(scale * np.broadcast_to(v, xs_label.shape) for v in (v_x, v_y))
