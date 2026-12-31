Virtual lab
=======================================
   
VirtualExperiment
-----------------
   
.. autoclass:: muDIC.vlab.virtualExperiment.VirtualExperiment
   :members:


Downsampler
-----------

.. automodule:: muDIC.vlab.downsampler
   :members:

.. autoclass:: muDIC.vlab.downsampler.Downsampler
   :members:

.. autofunction:: muDIC.vlab.downsampler.coord_subpos

ImageDeformer
-------------

.. autofunction:: muDIC.vlab.image_deformer.imageDeformer_from_defGrad
.. autofunction:: muDIC.vlab.image_deformer.imageDeformer_from_uFunc
.. autofunction:: muDIC.vlab.image_deformer.imageDeformer_from_vFunc

.. automodule:: muDIC.vlab.image_deformer
   :members:

.. autoclass:: muDIC.vlab.image_deformer.ImageDeformer
   :members:


.. autofunction:: muDIC.vlab.image_deformer.deformation_gradient
.. autofunction:: muDIC.vlab.image_deformer.num_diff

Velocity fields
---------------

.. autofunction:: muDIC.vlab.velocity_fields.integrate_velocity
.. autofunction:: muDIC.vlab.velocity_fields.displacement_from_velocity
.. autofunction:: muDIC.vlab.velocity_fields.material_displacement
.. autofunction:: muDIC.vlab.velocity_fields.velocity_from_grid
.. autofunction:: muDIC.vlab.velocity_fields.image_pair_from_vFunc
