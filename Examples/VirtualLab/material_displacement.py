# %% Preamble
# Shows how to get material displacements from a reference image and a
# velocity field v(x,y), at a grid of points selected on the image
import numpy as np
from muDIC import vlab

import matplotlib.pyplot as plt
plt.ion()

np.random.seed(1)

# True: select the grid with the mouse. False: use the corners given below
use_gui = False

# %% Generate Image Pair and Velocity Field
# Replace im_a, v_x, v_y by your own image and (predicted) velocity field
img_shp = (512, 512)

sp_im = vlab.rosta_speckle(img_shp,
                           dot_size=4,
                           density=0.62,
                           smoothness=4.0)

vfun = vlab.deformation_fields.harmonic_bilat
vpars = dict(ampx=12.0, ampy=-8.0,
             omegax=2*np.pi/img_shp[1], omegay=2*np.pi/img_shp[0])

im_a, im_b, (v_x, v_y) = vlab.image_pair_from_vFunc(sp_im, vfun, **vpars)

# %% Select Points and Get Displacements
# Drag a rectangle to place the grid, arrow keys to move it,
# W/X: more/fewer rows, A/D: more/fewer columns, OK: finish
plt.close('all')  # The selection waits until all figures are closed
Xs, Ys, u_x, u_y = vlab.material_displacement(im_a, v_x, v_y,
                                              Xc1=50, Xc2=450,
                                              Yc1=50, Yc2=450,
                                              n_elx=16, n_ely=16,
                                              GUI=use_gui)

# Compare to the displacements from the exact velocity field
ue_x, ue_y = vlab.displacement_from_velocity(Xs, Ys, vfun, **vpars)
print('Grid of %d x %d points' % Xs.shape)
print('max |u|           : %.4f px' % np.hypot(u_x, u_y).max())
print('max |u - u_exact| : %.4f px' % np.hypot(u_x-ue_x, u_y-ue_y).max())

# %% Plot
fsz = 16
plt.rc('font', size=fsz)
fig = plt.figure(1, figsize=(15, 9))
fig.clf()

ax1 = plt.subplot(2, 3, 1)
plt.imshow(im_a, cmap='gray')
plt.plot(Xs, Ys, 'r-', Xs.T, Ys.T, 'r-', lw=1)
plt.title('$A$, points $X$')

ax2 = plt.subplot(2, 3, 2)
plt.imshow(im_b, cmap='gray')
plt.plot(Xs+u_x, Ys+u_y, 'r-', (Xs+u_x).T, (Ys+u_y).T, 'r-', lw=1)
plt.title('$B$, points $X+u$')

ax3 = plt.subplot(2, 3, 3)
plt.imshow(im_a, cmap='gray', alpha=0.4)
plt.quiver(Xs, Ys, u_x, u_y, color='r', angles='xy')
plt.title('$u(X)$')

ax4 = plt.subplot(2, 3, 4)
plt.imshow(v_x, cmap='RdBu')
plt.title('$v_x(x)$')
plt.colorbar()

ax5 = plt.subplot(2, 3, 5)
plt.pcolormesh(Xs, Ys, u_x, cmap='RdBu', shading='gouraud')
plt.gca().invert_yaxis()
plt.gca().set_aspect('equal')
plt.title('$u_x(X)$')
plt.colorbar()

ax6 = plt.subplot(2, 3, 6)
plt.pcolormesh(Xs, Ys, u_y, cmap='RdBu', shading='gouraud')
plt.gca().invert_yaxis()
plt.gca().set_aspect('equal')
plt.title('$u_y(X)$')
plt.colorbar()
plt.tight_layout()
plt.show()
