Bragg hydrodynamic modulation in OceanSAR
=========================================

Assessment
----------

The chunked SAR path applied the hydrodynamic power gain to one travelling
Bragg branch. The standard path used both branches, but clipped the surface
field in place. Both paths now apply the same nonnegative gain to both
branches before caching power, preserve the unfloored field, and take the
square root only when converting power to field amplitude.

The legacy transfer is nearly in quadrature with long-wave elevation at its
default rate. A sign change would move its peak to the opposite face and
leave it in quadrature. OceanSAR keeps this historical transfer as the
default, including its sharp 20 m cutoff and its omission of the separately
evaluated monochromatic swell. Both transfers act on directional swell
represented in the Fourier coefficients. Orbital straining includes the
analytic monochromatic swell once, on global coordinates in a periodic scene.

Kleinherenbrink et al. discuss Bragg scattering and the long-wave contributions
to wave Doppler. Their reduced Doppler calculation omits the Bragg
hydrodynamic contribution before Eq. (31). This matches the active stereoid
``RIM2023`` transfer in both polarization paths at revision ``85591b5``. The Bragg and specular
hydrodynamic terms are zero, while the breaking-wave term is explicit.
OceanSAR can match the Bragg switch with ``use_hmtf=False``. Kudryavtsev et
al., Sect. 3.1, derive a Bragg-scale response from the short-wave action
balance. That provides a basis for a separate, testable Bragg closure.

Reduced orbital-straining model
-------------------------------

For progressive elevation with spatial and temporal phase
:math:`\mathbf K\cdot\mathbf x-\Omega t`, the fractional Bragg-power
perturbation is the real part of the transfer times complex elevation.
The implemented isotropic orbital-straining limit is

.. math::

   T_B = \frac{-K m_B(\hat{\mathbf q}\cdot\hat{\mathbf K})^2}
               {1+i\mu_B/\Omega},
   \qquad m_B = \frac{\partial\ln N_0}{\partial\ln q}.

The logarithmic slope is evaluated around nominal monostatic resonance
:math:`q_B=2k_r\sin\theta`. OceanSAR's omnidirectional short-wave spectrum
is converted to the radial part of Cartesian action as
:math:`N_0\propto S_{1D}/(q\omega_B)`. This includes the derivatives of
the Jacobian and gravity-capillary dispersion. One slope is used per
nominal incidence. The transfer shares the ocean module's intrinsic
long-wave frequency and horizontal orbital velocity convention. It assumes
negligible short-wave group advection relative to the modulating wave,
omits angular gradients of the short-wave action, and keeps geometric tilt
in the existing scattering model. The two opposite Bragg directions have
the same gain under these assumptions. Direction-dependent relaxation,
breaker coupling and a finite-depth orbital correction need separate
validation.

For negative :math:`m_B` the weak-relaxation response enhances parallel
Bragg power near the crest and tends to zero for a perpendicular look.
Positive :math:`\mu_B` rotates the transfer by
:math:`-\arctan(\mu_B/\Omega)` and attenuates it by
:math:`[1+(\mu_B/\Omega)^2]^{-1/2}`. The example rate of 0.0025 s⁻¹
is inherited as a comparison value. At 100 m in deep water it gives a
phase near −0.18° for the straining response. Observations would be needed
to estimate the rate.

The surface packs both progressive coefficients with their respective
transfer before the inverse FFT. The isotropic projection uses three real
tensor fields. These are synthesized only for the straining model and can
be projected onto the local nominal Bragg direction on demand. The cross
component treats the Fourier Nyquist axes explicitly. Wave state files are
independent of the choice of scattering transfer. Raw products record the
selected model and the straining parameters when applicable.

Configuration and figures
-------------------------

In ``[srg]``, use ``use_hmtf=False`` for the unmodulated comparison,
``hmtf_model=legacy`` for the old transfer, and ``hmtf_model=orbital_straining``
with ``use_hmtf=True`` for the new model. The latter uses
``hmtf_relaxation_rate`` in s⁻¹ and ``hmtf_min_wavelength`` in metres.
The wavelength cutoff controls scale separation and is independent of
the relaxation rate. The specular and breaker terms of the SWB model
remain separate from this comparison.

Set ``plot_diagnostics=True`` in ``[ocean]`` in either SAR example to
write ``ocean_plots/ocean_fields.png`` and ``ocean_plots/ocean_transects.png``.
The figures show surface height, range and azimuth slopes, and unfloored
fractional Bragg power modulation at the scene epoch and nominal
cross-track look. The two cuts use the marked central rows and columns.
The periodic backend samples display pixels from the surface provider
without expanding the complete ocean.

Numerical ROSE-L comparison
---------------------------

``Notebooks/hmtf_gmf.ipynb`` runs the ``scatstats.radar_stats`` model on
the same seeded ocean realization for each transfer. NRCS is averaged
in linear power. Doppler includes both signed Bragg propagation velocities
and the power-weighted range rate, with raw-data sign
:math:`f_D=-2f_0\dot R/c`. The finite-lag estimate is available separately.
The notebook retains the minimum, mean, RMS and floor fraction of the
unclipped modulation. The floor is a safeguard for the linear closure.
It changes mean gain when it is active.

The wind-only comparison used 1.2575 GHz HH and VV, a 1.024 km square at
4 m grid spacing, four paired seeds, 18 look azimuths, and incidence
angles of 30°, 35° and 40°. Current and imposed swell were disabled.
The table gives the range over look azimuth of the ensemble change from
the unmodulated VV case at 35° incidence.

================  =====================  =====================  ====================  ======================
Wind (m/s)        Legacy ΔNRCS (dB)      Straining ΔNRCS (dB)   Legacy ΔDoppler (Hz)  Straining ΔDoppler (Hz)
================  =====================  =====================  ====================  ======================
5                 −0.039 to +0.039       0.000 to +0.001        +0.066 to +0.076      −0.050 to +0.050
8                 −0.262 to +0.247       0.000 to +0.012        +0.488 to +0.688      −0.373 to +0.373
12                −0.445 to +0.402       +0.001 to +0.023       +1.045 to +1.607      −0.737 to +0.737
================  =====================  =====================  ====================  ======================

The legacy response adds a positive Doppler shift across look azimuth in
this experiment. Orbital straining changes sign between the upwind and
downwind views and is weaker near crosswind. Across the complete sweep
the maximum floor fractions were 0.039% for legacy and 0.0076% for
orbital straining. These are numerical GMFs for the specified surface and
scattering model. Observational calibration of the relaxation and longer
sea states remains open.

References
----------

* Kleinherenbrink et al. (2026), The Harmony Scientific Workbench-Part 1.
  Sections III and V of the `public preprint
  <https://d197for5662m48.cloudfront.net/documents/publicationstatus/304874/preprint_pdf/f52e820ae6c67f37a13bc66144d9c5c1.pdf>`_.
  `Published article <https://doi.org/10.1109/TGRS.2026.3710599>`_.
* Kudryavtsev, Hauser, Caudal and Chapron (2003), A semiempirical model of
  the normalized radar cross section of the sea surface, Part 2.
  `Section 3.1 and Eqs. (24), (28) and (30)
  <https://doi.org/10.1029/2001JC001004>`_.
* Elfouhaily, Chapron, Katsaros and Vandemark (1997), A unified directional
  spectrum for long and short wind-driven waves.
  `Directional spectrum <https://doi.org/10.1029/97JC00467>`_.
