# SAR raw generation, system errors and focusing

`oceansar.radarsim.sar_raw_nompi.sar_raw` writes ideal, uncalibrated complex
samples to `[sim] raw_file`. Its scalar `cal_factor` converts simulator field
amplitudes to the calibrated raw-data amplitudes previously produced by the
raw generator. Geometry, channel baselines, reference range history and NRCS
metadata remain in the same file.

`oceansar.radarsim.sar_system_errors.sar_system_errors` reads that ideal file
and writes `[sim] sys_raw_file` (default `raw_data_sys.nc`). For now it applies

```
raw_system = cal_factor * raw_ideal + noise
E[abs(noise)**2] = 10**(nesz_db / 10)
```

The noise is circular complex Gaussian, with NESZ taken from `[srg] nesz`.
Set NESZ to `-inf` for calibration without receiver noise. Calibration lives
beside this noise model so a future receiver model can refer its noise back
to simulator units and defer calibration until SAR processing. No sample
quantization has been added.

The stage preserves variable dtypes and metadata and processes one channel
and polarization in blocks of pulses. Fixed `[sim] seed` gives independent,
reproducible HH/VV noise streams; changing the block size does not change the
realization. New ideal files are marked `raw_data_state=ideal`; processed files
record their calibration/noise state and cannot be passed through this stage
again. Raw files from the old generator already include calibration and noise
and must be regenerated.

Both `oceansar_sarsim` and `Notebooks/sarsim.ipynb` explicitly orchestrate these
steps whenever SAR focusing is enabled, even when ideal raw generation is skipped:

1. Call `sar_system_errors` to generate the system raw file.
2. Call `sar_focus` with that file as input.
3. Delete the temporary system raw file after successful focusing.

The orchestration stays in each entry point so reconstruction stages, including
MAPS, can be inserted there. The ideal file remains available for further noise
realizations or receiver models. An intermediate is retained when processing
fails. Downstream DC/ATI processing uses the SLC.

Standalone processing, retaining the system raw file for inspection:

```sh
python -m oceansar.radarsim.sar_system_errors -c par/sim_example_rosel.cfg
```

## Diagnostic figures

ScanSAR focusing saves the range coordinate (`scansar_slant_range`), the
geometric burst span (`scansar_burst_doppler_bandwidth`), and its margin relative to
the processed common band (`scansar_doppler_bandwidth_margin`) in the SLC.
The span uses the acquired burst duration and the hyperbolic range model for
a target at burst center. With `plot_save` or `plot_show` enabled, the
`plot_scansar_doppler_bandwidth` figure displays both bandwidths and the margin.

In `[processing]`, `scansar_doppler_bw_limit=400` caps the processed ScanSAR
bandwidth at 400 Hz for that run. Omit the limit to use the mode's `proc_bw`.
When the minimum burst-to-processed bandwidth ratio over the retained swath
exceeds `scansar_hybrid_min_bandwidth_ratio` (default `1.1`), the focuser uses
a beam-centred aperture where it fits and rests it against the appropriate
burst edge elsewhere. The ratio, threshold and deramp model are saved in the
SLC. A smaller bandwidth trades azimuth resolution for aperture placement.

`sar_raw` no longer takes the unused `errors_file` and `reuse_errors_file`
arguments. Its interface is `sar_raw(cfg_file, output_file, ocean_file,
reuse_ocean_file=False, plot_save=True, bistatic=False, dau=0)`.

# Ocean initial conditions

## Periodic azimuth regions

To simulate a 50 km along-track by 10 km ground-range scene with a 10 km
Fourier repeat, set the following in the run configuration.

```ini
[ocean]
Lx=10000
Ly=50000
periodic_azimuth_length=10000
```

Set `srg.factorize=True`. Periodic regions use the production factorized raw
generator with Bragg, Kodis and point targets. `periodic_azimuth_length=None`
selects the ordinary full-scene ocean. The configured length determines the
Fourier repeat and the regional memory budget. The realized period follows the
surface grid spacing and FFT sample count. Each processing region covers whole
factorization blocks and the final one can be shorter.

The saved ocean state contains one set of Fourier coefficients and the full
scene length. Reuse it with the same scene length and requested period. The raw
header records the realized period, the maximum regional row count and the
full acquisition geometry. Fourier waves repeat along azimuth. Monochromatic
swell is evaluated at global coordinates, and Bragg draws are keyed by global
row so the same swell phase and scatterers are seen when the work is regrouped.

The raw generator keeps one region's coarse profiles and scattering caches at
a time. It restores each block's range migration and phase before adding its
contribution to the shared complex raw grid. The raw accumulator, range grid
and antenna lookup table still depend on the acquisition and scene extent.
The ``SAR raw echoes`` progress bar spans all regions and names the active
pass. Its percentage measures work across the three passes, weighted by
region size. Writing the raw file follows echo generation.
Detailed ATI truth diagnostics can still allocate full-scene velocity arrays.
A longer scattering scene contributes to the same ScanSAR burst, so change
the acquisition schedule separately if more along-track images are needed.

## Ocean state files

New `ocean.nc` files use xarray with the `h5netcdf` backend. They contain native
complex `wave_coefs`, one-dimensional `kx`/`ky` axes and scalar initialization
metadata, including depth, RMS slopes and monochromatic swell phase. These are
Fourier initial conditions, not surface snapshots or a time series. Native
coefficient precision is retained, including complex128 inputs when present.

The old format used two float64 coefficient rasters and two float32 wavenumber
rasters: approximately 24 bytes per cell. A native complex64 file uses about
8 bytes per cell plus the small axes and metadata. Large existing examples
therefore shrink from roughly 615 MiB to 205 MiB without quantizing the
complex64 coefficients generated by OceanSurface. Old split-component files
are intentionally unsupported and should be regenerated.

Read new files explicitly with `xr.open_dataset(path, engine='h5netcdf')`, or
use `OceanSurface.load`. The full complex spectrum is retained; it is not
assumed Hermitian. The surface class reconstructs its in-memory grids and
propagated fields from these initial conditions.

# Shared utilities

Common numerical utilities now use `drama.utils`: FFT sizing, smoothing,
resampling, dB conversion, logging and parameter-file selection. OceanSAR keeps
its simulation-specific random streams and geometry. `oceansar.utils.misc`
contains re-exports and thin adapters for historical argument names, rather
than duplicate numerical implementations.
