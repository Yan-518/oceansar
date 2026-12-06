OceanSAR
========

OceanSAR simulates synthetic aperture radar (SAR) and other radars observations 
of the ocean. Staring from directional wave spectra, it generates time-evolving 
ocean surfaces, models Bragg and specular scattering, and simulates single- and
multichannel radar acquisitions. SAR configurations include stripmap and
ScanSAR, with configurable along-track and cross-track baselines for
quasi-monostatic geometries.

Start with a notebook
=====================

Jupyter notebooks are the easiest way to run OceanSAR. They let you choose
a configuration, run the simulation in stages, and inspect progress and
diagnostic plots as you work.

* `SAR simulation <Notebooks/sarsim.ipynb>`_ is the main notebook for generating
  raw echoes and focusing them into single-look complex (SLC) images. Depending
  on the configuration, it can also estimate Doppler centroids, process
  interferometry and along-track interferometry (ATI), and compute wave
  cross-spectra. Start with the small `stripmap example <par/sim_example.cfg>`_
  or use the `ROSE-L example <par/sim_example_rosel.cfg>`_ for ScanSAR.
* `Hydrodynamic modulation GMFs <Notebooks/hmtf_gmf.ipynb>`_ compares the
  legacy and orbital-straining transfers against unmodulated NRCS and Doppler.


Open the notebook with a Python kernel that has OceanSAR and its dependencies
available. Set ``cfg_file`` to the path of your chosen configuration and set
``path`` in its ``[sim]`` section to a writable output directory. The run flags
in ``[sim]`` select which stages to execute. In the SAR notebook, run the setup,
configuration, and **Run oceansar** cells in order. The **Wave cross-spectra**
cell can also be run separately using existing SLC and ocean files. 

Performance and large scenes
============================

OceanSAR is optimized for fast simulation, including the computationally
intensive step of generating raw radar echoes. The simulator also offers
memory-saving options for larger scenes on machines with limited RAM.

For long SAR scenes where a repeating ocean surface is appropriate, set
``[ocean] periodic_azimuth_length`` to a repeat length in metres and enable
``[srg] factorize=True``. OceanSAR processes successive along-track regions
and combines their echo contributions into one raw data product. Choose
``[sim] memory_limit_gib`` to monitor memory use and stop a SAR stage as it
approaches the configured budget. See the `SAR processing guide
<SAR_PROCESSING.md>`_ for details.

Command-line runs
=================

For scripted or unattended SAR runs, the command-line entry point is also
available. From the repository root, with the configuration set up as
described above, run::

    python -m oceansar.radarsim.oceansar_sarsim par/sim_example.cfg

Project history
===============

OceanSAR began as Wavesim, an IDL simulator of marine radar images developed by
Paco López-Dekker for Prosensing Inc. in 2003. Gordon Farquharson extended it to
simulate FOPAIR acquisitions and later SAR images. Gerhard Marull Paretas
ported the code to Python in 2011 and added MPI support for wave simulation and
physical optics scattering models.

The Python code became the basis for OASIS, a tool for simulating along-track
interferometric acquisitions for future European C-band SAR systems. The
Microwaves and Radar Institute at DLR carried out that work for the European
Space Agency. Paco López-Dekker later added partial support for polarimetric
acquisitions and formation-flying concepts, and developed a version for the
SKIM mission concept.

Development goals
=================

* Add scattering models for breaking waves and whitecaps.
* Extend simulation capabilities to bistatic geometries, with Harmony as a
  reference scenario.
