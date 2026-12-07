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


C-band comparison with CMOD5.N and CDOP
---------------------------------------

The C-band notebook uses ``par/sim_example.cfg`` at 5.4 GHz, with
30° incidence, 5 m/s wind, the configured oblique directional swell,
a 1.024 km square at 2 m spacing, four paired seeds, and 24 look
directions. The wind-only control removes the directional swell and
keeps the other settings. The wind-relative angle uses 0° upwind and
180° downwind. CMOD5.N is used for VV NRCS at neutral-equivalent 10 m wind.
CDOP uses its native ASAR Doppler convention and Hz. Both reference
implementations are read from stereoid revision ``85591b5``.

For VV with the configured swell, CMOD5.N gives −13.02 dB upwind and
−13.28 dB downwind, compared with −15.60 dB and −15.61 dB with orbital
straining. The mean dB difference across look azimuth is −2.73 dB.
CDOP gives +21.12 Hz upwind and −14.74 Hz downwind. The orbital-straining
GMF gives +10.90 Hz and −10.82 Hz. These model differences are larger
than the changes from switching on either hydrodynamic transfer.

To isolate the contribution of the transfer, define
:math:`d(\phi)=f_D^{\mathrm{hMTF}}(\phi)-f_D^{\mathrm{off}}(\phi)`
for each seed, then compare
:math:`[d(\phi)\pm d(\phi+180^\circ)]/2`. The table gives the ensemble
changes for orbital straining, and the maximum absolute even and odd
components across the VV azimuth sweep.

==================  ==============  ================  ================  ================
Sea state           Upwind (Hz)     Downwind (Hz)     Peak even (Hz)    Peak odd (Hz)
==================  ==============  ================  ================  ================
Configured swell    +0.1844         −0.1815           0.0021            0.2064
Wind only           +0.1723         −0.1710           0.0009            0.1717
==================  ==============  ================  ================  ================

The crest-centred transfer enhances long-wave crest power for both look
directions. The horizontal velocity projection reverses sign, giving
the dominant odd contribution to signed Doppler. The vertical projection
keeps its sign and can contribute an even term when the transfer has a
quadrature component. The scattering weights and the finite sea
realizations also affect the symmetry. At the two crosswind looks the
configured swell changes Doppler by about ±0.09 Hz, compared with less
than 0.001 Hz in the wind-only control.


C-band sensitivity to grid spacing, Bragg spectrum and relaxation
-----------------------------------------------------------------

The resolution comparison keeps the scene dimensions and matches the
complex Fourier coefficients of the wave modes present on both grids.
The 1 m grid adds shorter resolved waves and their slopes. Both grids have
choppy waves and orbital straining enabled. The rows below report the VV
azimuth RMSE at 5 m/s and 30° incidence for the same C-band case. The
separate relaxation and native directional spectrum runs use the configured
2 m grid. Their ocean realizations are paired across scattering models.

.. list-table::
   :header-rows: 1

   * - Bragg spectrum and spreading
     - Grid (m)
     - CMOD5.N RMSE (dB)
     - CDOP RMSE (Hz)
   * - Elfouhaily spectrum and spreading
     - 2
     - 2.74
     - 5.31
   * - Elfouhaily spectrum and spreading
     - 1
     - 2.54
     - 4.43
   * - Romeiser spectrum, Elfouhaily spreading
     - 2
     - 0.53
     - 4.90
   * - Romeiser spectrum, Elfouhaily spreading
     - 1
     - 0.38
     - 4.04
   * - Romeiser spectrum and spreading
     - 2
     - 0.68
     - 5.57
   * - Kudryavtsev spectrum with stereoid spreading
     - 2
     - 4.94
     - 5.33

Romeiser's radial spectrum brings up the mean NRCS here. With Elfouhaily
spreading it comes closest to both reference curves at 1 m. The Kudryavtsev
curve gives a lower mean NRCS in this setup. OceanSAR evaluates the spectrum
within its own scattering model. The Harmony workbench also includes a
distinct return from breaking waves. Fast breaking fronts could contribute
to the measured mean Doppler through that return.

For relaxation rates of 0.0025, 0.1, 0.4 and 1 s⁻¹, the peak even part of
the Doppler change from modulation off is 0.002, 0.057, 0.146 and 0.180 Hz,
respectively. CDOP's upwind–downwind pair has a total even component of
3.19 Hz. Rotating the Bragg modulation off the crest increases the even
response in this case, and the change is small relative to CDOP's asymmetry.

Tilt from waves below the surface grid resolution
-------------------------------------------------

Set ``bragg_unresolved_tilt=True`` in ``[srg]`` or in the GMF notebook
to include slopes from waves that the surface grid cannot represent. The
closure assumes independent, zero-mean Gaussian slopes within the
unresolved part of the tilt band. Its upper wavenumber is :math:`k_0/4`,
following the monostatic RIM limit. At 5.4 GHz this corresponds to a
wavelength of 22.2 cm. The lower bound is the edge of the resolved Fourier
rectangle. A configured surface wavelength cutoff further restricts that
rectangle. For unequal :math:`\Delta x` and :math:`\Delta y`, the missing
band therefore depends on wave azimuth.

The direction-dependent slope variance comes from the chosen Bragg wave
spectrum and its spreading. Given Cartesian elevation density
:math:`S(\mathbf k)`, the unresolved covariance and its projection onto the
horizontal look direction :math:`\hat{\boldsymbol\ell}` are

.. math::

   C_{ij}=\int_{\mathrm{unresolved},\,k < k_0/4} k_i k_j S(\mathbf k)\,d^2\mathbf k,
   \qquad m_u = \hat{\boldsymbol\ell}^{\mathsf T}C\hat{\boldsymbol\ell}.

Each Bragg power at resolved along-look slope :math:`s` is averaged over
a normal slope increment of variance :math:`m_u`. The resolved transverse
slope is held fixed. The SAR lookup precomputes this expectation by
Gaussian convolution in the parallel slope coordinate, with extra samples
for the Gaussian tails. The direct evaluator uses Gaussian quadrature.
Both evaluate each travelling Bragg branch and polarization separately,
then apply the existing resolved-wave hMTF. Raw data and numerical GMFs
record the tilt cutoff and the unresolved slope covariance.

For the 2 m C-band VV comparison above, the correction increases the
azimuth-mean NRCS by 1.22 dB for Elfouhaily, 1.92 dB for Kudryavtsev, and
0.60 dB for Romeiser with Elfouhaily spreading. The resulting azimuth RMSE
against CMOD5.N is 1.58, 3.55 and 0.33 dB, respectively. Relative to
CMOD5.N the crosswind deficit remains 2.08 dB for Elfouhaily and 6.14 dB
for Kudryavtsev. The latter is within 0.55 dB at the upwind and downwind
looks. CDOP RMSE falls from 5.30 to 4.27 Hz for Elfouhaily and from 5.33
to 4.30 Hz for Kudryavtsev, through the change in the power weights of
resolved orbital motions and the two Bragg branches.

In the same C-band case, the four paired surface realizations were also
compared across grids with the correction enabled. Within 20° of the range
axis, the RMS NRCS difference between 2 × 2 m and 1 × 1 m fell from 0.24 to
0.08 dB for Elfouhaily and from 0.26 to 0.16 dB for Romeiser with Elfouhaily
spreading. The corresponding Doppler difference with tilt was about 1.3 Hz
for both spectra. The Romeiser 1 × 2 m grid, with 1 m in ground range,
retained agreement with the 1 × 1 m grid to 0.01 dB and 0.34 Hz in this
sector. These are differences between ensemble GMFs from the same scene.

The Kudryavtsev short-wave spectrum already includes the generation of
roughness by longer breaking waves. Direct radar returns from breaking
fronts are a separate contribution in RIM. Their power can matter even
at crosswind, where the signed projections of their velocities partly
cancel. A separate direct return would require both a power model and a
Doppler model for the breaking fronts.


Optional Kudryavtsev Bragg spectrum
-----------------------------------

Use ``scat_bragg_spec=kudry_stereoid`` in ``[srg]`` with stereoid on the
Python path. Keep ``spec_model=elfouhaily`` in ``[ocean]`` for the resolved
wave surface. The Bragg calculation uses stereoid's native directional
spectrum for both signs of the Bragg vector, so ``scat_bragg_spread``
does not enter this calculation. OceanSAR converts stereoid's curvature
spectrum :math:`B(k,\phi)` to Cartesian elevation density :math:`B/k^4`.
The angular integral with the polar Jacobian supplies the radial spectrum
for the orbital-straining action slope.

The stereoid blend is evaluated on the forward template's polar grid
with 128 radial samples from 500 m to 5 mm wavelength and 72 angular
samples. It retains the smooth Elfouhaily–Kudryavtsev transition centred
at :math:`10k_p`, tested against stereoid revision ``85591b5``. At 5 m/s
and 500 km fetch that is about 2.84 rad/m, or 2.21 m wavelength.
The axis Nyquist wavelengths on the two explicit surface grids are
4 m and 2 m. The hMTF driver cutoff is 20 m and nominal Bragg resonance
is at 5.55 cm. The blend applies within the Bragg spectral lookup. The
grid sets which waves contribute explicit facet slopes, while the hMTF
cutoff sets which waves drive the Bragg modulation.

Set ``run_cband_bragg_study=True`` in ``Notebooks/hmtf_gmf.ipynb`` to
repeat the controls and export the underlying per-seed GMFs if an output
folder is set.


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
* Kudryavtsev et al. (2014), Impact of wind waves on the air-sea fluxes.
  `Section 2 and Appendix A <https://doi.org/10.1002/2013JC009412>`_.
* Romeiser, Alpers and Wismann (1997), An improved composite surface model
  for the radar backscattering cross section of the ocean surface, Part 1.
  `Spectrum optimization and validation <https://doi.org/10.1029/97JC00190>`_.
* Hersbach (2008), CMOD5.N, a C-band geophysical model function for
  equivalent neutral wind. `ECMWF technical memorandum
  <https://www.ecmwf.int/en/elibrary/74795-cmod5n-c-band-geophysical-model-function-equivalent-neutral-wind>`_.
* Mouche et al. (2012), On the Use of Doppler Shift for Sea Surface Wind
  Retrieval From SAR. `CDOP <https://doi.org/10.1109/TGRS.2011.2174998>`_.
