.. image:: images/logo.jpeg


Piratical
=========

Piratical is a public python package for finding and reducing public JWST NIRSpec microshutter array (MSA) data.

What can Piratical do?
----------------------

The basic Piratical workflow is to first generate a catalogue of objects you'd like to know whether any NIRSpec data is available for. Feeding this into Piratical generates a list of available observations, and the code can then be used to process these through the JWST Calibration Pipeline. For practical examples see the `iPython notebook examples <https://github.com/ACCarnall/piratical_pipeline/tree/master/examples>`_.

How does Piratical work?
------------------------

The Piratical code is developed and can be viewed `at GitHub <https://github.com/ACCarnall/piratical_pipeline>`_. The code is described in `Carnall et al. (2026) <https://www.arxiv.org/abs/2612.99999>`_.


Citing Piratical
----------------

If you find Piratical useful for your research, please include a citation to `Carnall et al. (2026) <https://www.arxiv.org/abs/2612.99999>`_ in any resulting publications.

Acknowledgements
----------------

A few of the most important projects on which Piratical relies are:

 - `The JWST Calibration Pipeline <https://github.com/spacetelescope/jwst>`_
 - `The MastQuery package <https://github.com/gbrammer/mastquery>`_

API Documentation
-----------------

.. py:currentmodule:: piratical
.. autoclass:: piratical.piratical_pipeline

 .. toctree::
    :maxdepth: 1
    :hidden:
