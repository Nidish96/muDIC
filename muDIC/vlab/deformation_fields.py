import numpy as np
from scipy import ndimage


def harmonic_x(xs, _, amp=1.1, omega=0.05 * np.pi, Cx=0, Cy=0, frame=1):
    """
    Displacement field being sinusoidal along the x-axis


    Parameters
    ----------
    xs : array
        The x-coodinates
    ys : array
        The y-coordinates
    omega : float
        The angular frequency in radians/pixel
    Cx : float
        X Location of the center for the deformation
    Cy : float
        Y Location of the center for the deformation


    Returns
    -------
    u_x,u_y : array
        The displacement field values in each direction

    """

    # Center around x and y
    xs = xs.astype(float)

    xs_mapped = amp * np.sin(omega * (xs-Cx)) * float(frame)
    return xs_mapped, np.zeros_like(xs_mapped)


def harmonic_y(_, ys, amp=1.1, omega=0.05 * np.pi, Cx=0, Cy=0, frame=1):
    """
    Displacement field being sinusoidal along the y-axis


    Parameters
    ----------
    xs : array
        The x-coodinates
    ys : array
        The y-coordinates
    omega : float
        The angular frequency in radians/pixel
    Cx : float
        X Location of the center for the deformation
    Cy : float
        Y Location of the center for the deformation    


    Returns
    -------
    u_x,u_y : array
        The displacement field values in each direction

    """

    # Center around x and y
    ys = ys.astype(float)

    ys_mapped = amp * np.sin(omega * (ys-Cy)) * float(frame)
    return np.zeros_like(ys_mapped), ys_mapped


def linear_x(xs, _, slope=0.001, Cx=np.nan, Cy=np.nan, frame=1):
    """
    Displacement field being linearly increasig along x with zero in the center


    Parameters
    ----------
    xs : array
        The x-coodinates
    ys : array
        The y-coordinates
    slope : float
        Displacement increment per pixel along X
    Cx : float
        X Location of the center for the deformation
    Cy : float
        Y Location of the center for the deformation
    

    Returns
    -------
    u_x,u_y : array
        The displacement field values in each direction

    """

    # Center around x and y
    xs = xs.astype(float)
    if np.isnan(Cx):
        center = (xs.max() + xs.min()) / 2.
    else:
        center = Cx

    xs_mapped = float(frame) * slope * (xs - center)
    return xs_mapped, np.zeros_like(xs_mapped)


def linear_y(_, ys, slope=0.001, Cx=np.nan, Cy=np.nan, frame=1):
    """
    Displacement field being linearly increasig along y with zero in the center


    Parameters
    ----------
    xs : array
        The x-coodinates
    ys : array
        The y-coordinates
    slope : float
        Displacement increment per pixel along X
    Cx : float
        X Location of the center for the deformation
    Cy : float
        Y Location of the center for the deformation    

    Returns
    -------
    u_x,u_y : array
        The displacement field values in each direction

    """

    # Center around x and y
    ys = ys.astype(float)
    if np.isnan(Cy):
        center = (ys.max() + ys.min()) / 2.
    else:
        center = Cy

    ys_mapped = float(frame) * slope * (ys - center)
    return np.zeros_like(ys_mapped), ys_mapped


def harmonic_bilat(xs, ys, ampx=1.1, ampy=1.1,
                   omegax=0.05 * np.pi, omegay=0.05 * np.pi,
                   Cx=0, Cy=0, frame=1):
    """
    Displacement field being sinusoidal along the both axes


    Parameters
    ----------
    xs : array
        The x-coodinates
    ys : array
        The y-coordinates
    ampx : fload
        Amplitude in x
    ampy : fload
        Amplitude in y
    omegax : float
        The angular frequency in x
    omegay : float
        The angular frequency in y
    img_shape : tuple
        The shape of the field
    Cx : float
        X Location of the center for the deformation
    Cy : float
        Y Location of the center for the deformation

    Returns
    -------
    u_x,u_y : array
        The displacement field values in each direction

    """

    xs_mapped = ampx * np.sin(omegax * (xs-Cx)) * np.sin(omegay * (ys-Cy)) * \
        float(frame)
    ys_mapped = ampy * np.sin(omegax * (xs-Cx)) * np.sin(omegay * (ys-Cy)) * \
        float(frame)
    return xs_mapped, ys_mapped


def rigid_rotation(xs, ys, theta=np.pi/50, Cx=0, Cy=0, frame=1):
    """
    Displacement field from rigid rotation about the out of plane axis.

    Parameters
    ----------
    xs : array
        The x-coodinates
    ys : array
        The y-coordinates
    theta : float
        (default np.pi/50) Rotation angle
    Cx : float
        X Location of the center for the deformation
    Cy : float
        Y Location of the center for the deformation


    Returns
    -------
    u_x,u_y : array
        The displacement field values in each direction

    """

    xs_mapped = np.cos(theta * float(frame))*(xs-Cx) - \
        np.sin(theta * float(frame))*(ys-Cy) - (xs-Cx)
    ys_mapped = np.sin(theta * float(frame))*(xs-Cx) + \
        np.cos(theta * float(frame))*(ys-Cy) - (ys-Cy)
    return xs_mapped, ys_mapped


def random_smooth(xs, ys, seed=0, amp=1.0, wavelength=100., gradient=None,
                  Cx=0, Cy=0, frame=1):
    """
    Random, smooth displacement field

    The field is a bi-cubic B-spline surface with random control points on a
    regular grid. It is a function of the position and the seed only, and can
    hence be evaluated anywhere and be reproduced. It repeats itself after 64
    wavelengths.


    Parameters
    ----------
    xs : array
        The x-coodinates
    ys : array
        The y-coordinates
    seed : int
        Determines the random field
    amp : float
        The standard deviation of each displacement component. The largest
        values are typically three to four times higher.
    wavelength : float
        The shortest wavelength in the field in pixels, being twice the spacing
        of the control points. The standard deviation of the gradients is
        approximately 2.36 * amp / wavelength.
    gradient : 2x2 array, optional
        Uniform gradient [[dux/dx, dux/dy], [duy/dx, duy/dy]] which is added to
        the random field
    Cx : float
        X Location where the uniform gradient gives no displacement
    Cy : float
        Y Location where the uniform gradient gives no displacement


    Returns
    -------
    u_x,u_y : array
        The displacement field values in each direction

    """
    if wavelength <= 0:
        raise ValueError("The wavelength has to be larger than zero")

    n_ctrlpts = 128
    # Mean of the squared cubic B-spline basis along one axis, summed over the
    # control points. Used for obtaining the requested standard deviation.
    basis_variance = 151. / 315.

    ctrlpts = np.random.default_rng(seed).standard_normal(
        (2, n_ctrlpts, n_ctrlpts)) * amp / basis_variance

    coords = np.array([ys, xs], dtype=float) / (0.5 * wavelength)
    u_x, u_y = [ndimage.map_coordinates(ctrlpts_i, coords, order=3,
                                        mode="grid-wrap", prefilter=False)
                for ctrlpts_i in ctrlpts]

    if gradient is not None:
        (dxx, dxy), (dyx, dyy) = gradient
        u_x = u_x + dxx * (xs - Cx) + dxy * (ys - Cy)
        u_y = u_y + dyx * (xs - Cx) + dyy * (ys - Cy)

    return u_x * float(frame), u_y * float(frame)
