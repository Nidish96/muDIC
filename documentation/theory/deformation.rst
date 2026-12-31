############
Deformation
############

The image deformers map every pixel of the deformed image back to the undeformed image, where the grey scale value
is found by interpolation. The motion can be described in three ways:

* A deformation gradient, by ``imageDeformer_from_defGrad``
* A displacement field, by ``imageDeformer_from_uFunc``
* A stationary velocity field, by ``imageDeformer_from_vFunc``

Displacement fields
===================
The displacement field :math:`u(X)` is Lagrangian: It is a function of the position :math:`X` of the material point in
the undeformed image. The point is moved to

.. math::

    x = X + u(X)

The equation is solved for :math:`X` at every pixel :math:`x`. This requires that the field does not fold, i.e. that
two material points are not moved to the same position.

Velocity fields
===============
The velocity field :math:`v(x)` is Eulerian: It is a function of the position :math:`x` in space, regardless of which
material point is located there. The points move along

.. math::

    \frac{dx}{dt} = v(x), \qquad x(0) = X

where one frame corresponds to one unit of time. The field is stationary, i.e. it does not depend on time.
The material point found at a pixel is traced by integrating backwards in time, and no equations have to be solved.
A smooth velocity field never folds.

The material displacement follows by integrating forwards from the points of interest:

.. math::

    u(X) = x(1) - X = \int_0^1 v(x(t)) dt

which is done by ``displacement_from_velocity``. The integration is done by a fourth order Runge-Kutta scheme. The number
of steps is by default doubled until the estimated error is small. A fixed number of steps can be given by ``n_steps``.

Velocity and displacement fields are not interchangeable
--------------------------------------------------------
The functions in ``deformation_fields`` can be used as either of them, but the motions differ. As an example,
``linear_x`` stretches the image by a factor :math:`1 + s` for a slope :math:`s` when used as a displacement field,
and by a factor :math:`e^s` when used as a velocity field. ``rigid_rotation`` is a rotation when used as a displacement
field, but not a pure rotation when used as a velocity field. The velocity field of a rotation by :math:`\theta` per
frame is

.. math::

    v_x = -\theta (y - C_y), \qquad v_y = \theta (x - C_x)

``linear_x`` and ``linear_y`` are by default centered at the middle of the points they are given. As the velocity has
to be a function of the position only, ``Cx`` or ``Cy`` has to be given.

Random fields
-------------
``random_smooth`` makes a random field from a seed, and can be used as either a displacement or a velocity field. It is a
bi-cubic B-spline surface with random control points, and it is smooth: Its first and second derivatives are continuous.

The amplitude and the shortest wavelength are chosen freely, but together they determine the strains. The standard
deviation of the gradients is approximately ``2.36 * amp / wavelength``. The wavelength is also the limit for how local
the deformation can be. A field with a wavelength of 16 pixels describes strain variations over some 8 pixels, but not a
sharper strain localization or a crack. A uniform gradient can be added, giving stretch, shear and rotation.

Swapping two images
-------------------
If :math:`v` moves image A onto image B, then :math:`-v` moves image B onto image A. A function :math:`f` which finds
the stationary velocity field between two images therefore has the property

.. math::

    f(A, B) = -f(B, A)

This does not apply to the displacement field, as the displacement from B to A is given at the position of the points
in B:

.. math::

    u_{BA}(X + u_{AB}(X)) = -u_{AB}(X)

``image_pair_from_vFunc`` makes such pairs together with the velocity field. When the images are downsampled by a factor
:math:`n`, the velocities are divided by :math:`n` and are evaluated at the center of the downsampled pixels, which are
located at :math:`(i + 1/2) n - 1/2` in the high resolution image.

Limitations
-----------
* The stationary velocity field describes the motion from one image to another, and is not necessarily the path which
  the material followed.
* A smooth velocity field can not describe discontinuities such as cracks.
* Material which enters the image from outside is black, as for the other image deformers.


*********************
Module documentation:
*********************

See the API documentation of the virtual lab.
