"""Paired resolution, short-wave spectrum and relaxation controls for C-band GMFs."""

from copy import deepcopy

import numpy as np
import xarray as xr

from oceansar.scatstats.radar_stats import RadarSurface
from oceansar.spec.kudry_stereoid import KUDRY_STEREOID


def paired_grid_gmfs(cfg, *, spacings=(1., 2.), seeds, incidence, naz=24, bragg_spectrum=None):
    """Compare grids of equal physical size with the same retained Fourier modes."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError('Supply at least one ocean seed')
    spacings = sorted(float(spacing) for spacing in spacings)
    if not spacings or spacings[0] <= 0. or len(set(spacings)) != len(spacings):
        raise ValueError('Supply distinct positive grid spacings')
    if bragg_spectrum is not None:
        cfg = deepcopy(cfg)
        cfg.srg.scat_bragg_spec = bragg_spectrum
    cases = []
    for seed in seeds:
        settings = dict(seed=seed, ntimes=1, hmtf_model='orbital_straining', winddir=None, pol='vv')
        fine = RadarSurface(cfg, grid_spacing=spacings[0], **settings)
        grids = []
        for spacing in spacings:
            radar = fine
            if spacing > spacings[0]:
                radar = RadarSurface(cfg, grid_spacing=spacing, **settings)
                radar.copy_fourier_modes_from(fine)
            gmf = radar.gmf_dataset(incidence, naz, wind_relative=True).sel(polarization=['vv'])
            grids.append(gmf.expand_dims(spacing_m=[spacing]))
        cases.append(xr.concat(grids, dim='spacing_m').expand_dims(seed=[seed]))
    result = xr.concat(cases, dim='seed').expand_dims(wind_speed=[cfg.ocean.wind_U])
    result.attrs.pop('grid_spacing_m', None)
    result.attrs.update(long_modes_paired=1, hmtf_relaxation_rate_s_inv=fine.hmtf.relaxation_rate,
                        directional_swell=int(cfg.ocean.swell_dir_enable))
    return result


def short_wave_gmfs(cfg, *, seeds, incidence, naz=24, relaxation_rates=(.1, .4, 1.),
                    include_kudry=True):
    """Use paired ocean seeds for radial spectra, native spreading and relaxation."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError('Supply at least one ocean seed')
    settings = deepcopy(cfg)
    settings.ocean.spec_model = 'elfouhaily'
    rate = float(getattr(settings.srg, 'hmtf_relaxation_rate', .0025))
    cases = [
        ('elfouhaily_off', 'elfouhaily', 'elfouhaily', 'off', rate),
        ('elfouhaily', 'elfouhaily', 'elfouhaily', 'orbital_straining', rate),
        ('romeiser97', 'romeiser97', 'elfouhaily', 'orbital_straining', rate),
        ('romeiser97_full', 'romeiser97', 'romeiser97', 'orbital_straining', rate),
    ]
    if include_kudry:
        cases.append((KUDRY_STEREOID, KUDRY_STEREOID, 'native', 'orbital_straining', rate))
    for value in relaxation_rates:
        if float(value) != rate:
            cases.append((f'mu_{value:g}', 'elfouhaily', 'elfouhaily', 'orbital_straining', float(value)))

    results = []
    for name, spectrum, spreading, hmtf, relaxation in cases:
        settings.srg.scat_bragg_spec = spectrum
        settings.srg.scat_bragg_spread = spreading
        settings.srg.hmtf_relaxation_rate = relaxation
        samples = []
        for seed in seeds:
            radar = RadarSurface(settings, ntimes=1, seed=seed, hmtf_model=hmtf, winddir=None, pol='vv')
            gmf = radar.gmf_dataset(incidence, naz, wind_relative=True).sel(polarization=['vv'])
            samples.append(gmf.expand_dims(seed=[seed]))
        result = xr.concat(samples, dim='seed').expand_dims(case=[name])
        results.append(result.assign_coords(
            bragg_spectrum=('case', [spectrum]), bragg_spreading=('case', [spreading]),
            relaxation_rate_s_inv=('case', [relaxation if hmtf != 'off' else np.nan]),
            hmtf_model=('case', [hmtf])))
    result = xr.concat(results, dim='case').expand_dims(wind_speed=[cfg.ocean.wind_U])
    result.attrs.pop('short_wave_spectrum', None)
    result.attrs.pop('short_wave_spreading', None)
    result.attrs['directional_swell'] = int(cfg.ocean.swell_dir_enable)
    return result


def reference_errors(gmf, reference):
    """Report azimuth errors for the ensemble GMFs against the empirical curves."""
    ensemble = gmf.mean('seed')
    nrcs_db = 10*np.log10(ensemble.nrcs/reference.nrcs)
    doppler = ensemble.doppler_hz - reference.doppler_hz
    return xr.Dataset({
        'nrcs_mean_error_db': nrcs_db.mean('azimuth'),
        'nrcs_rmse_db': np.sqrt((nrcs_db**2).mean('azimuth')),
        'doppler_rmse_hz': np.sqrt((doppler**2).mean('azimuth')),
    })


def plot_bragg_study(grids, cases, reference):
    """Plot grid and spectrum comparisons and the relaxation-induced phase signature."""
    from matplotlib import pyplot as plt

    grids, cases, reference = (
        item.isel(wind_speed=0, incidence=0, polarization=0) for item in (grids, cases, reference))
    grids, cases = grids.mean('seed'), cases.mean('seed')
    figure, axes = plt.subplots(3, 2, layout='constrained', sharex=True, figsize=(12, 9))

    def line(axis, field, label, **style):
        x, y = field.azimuth.values, field.values
        axis.plot(np.r_[x, 360.], np.r_[y, y[0]], label=label, **style)

    comparisons = {
        'elfouhaily': 'Elfouhaily',
        'romeiser97': 'Romeiser spectrum',
        'romeiser97_full': 'Romeiser spectrum + spread',
        KUDRY_STEREOID: 'Kudryavtsev (stereoid)',
    }
    for column, (quantity, ref_model, ylabel) in enumerate((
            ('nrcs', 'CMOD5.N', 'NRCS [dB]'), ('doppler_hz', 'CDOP', 'Doppler [Hz]'))):
        data = (lambda field: 10*np.log10(field)) if quantity == 'nrcs' else (lambda field: field)
        for row in (0, 1):
            line(axes[row, column], data(reference[quantity]), ref_model, color='.15', linewidth=1.6)
            axes[row, column].set_ylabel(ylabel)
        for spacing in grids.spacing_m.values:
            line(axes[0, column], data(grids[quantity].sel(spacing_m=spacing)), f'{spacing:g} m')
        for name, title in comparisons.items():
            if name in cases.case.values:
                line(axes[1, column], data(cases[quantity].sel(case=name)), title)
    relax = cases.sel(case=[name for name in cases.case.values
                           if name == 'elfouhaily' or name.startswith('mu_')])
    doppler = relax.doppler_hz - cases.doppler_hz.sel(case='elfouhaily_off')
    azimuth = doppler.azimuth.values
    half = azimuth.size//2
    if not half or azimuth.size != 2*half or not np.allclose(azimuth[half:] - azimuth[:half], 180.):
        raise ValueError('Supply a full azimuth grid with opposite-look samples')
    opposite = doppler.roll(azimuth=half, roll_coords=False)
    even = .5*(doppler + opposite)
    for name in relax.case.values:
        label = f'{float(relax.sel(case=name).relaxation_rate_s_inv):g} s⁻¹'
        line(axes[2, 0], doppler.sel(case=name), label)
        line(axes[2, 1], even.sel(case=name), label)
    axes[0, 0].set_title('Paired surface resolution')
    axes[0, 1].set_title('Paired surface resolution')
    axes[1, 0].set_title('Bragg spectra at the configured grid')
    axes[1, 1].set_title('Bragg spectra at the configured grid')
    axes[2, 0].set_title('Orbital straining relative to modulation off')
    axes[2, 1].set_title('Even part under opposite looks')
    axes[2, 0].set_ylabel('Doppler change [Hz]')
    axes[2, 1].set_ylabel('Even Doppler change [Hz]')
    for axis in axes.flat:
        axis.legend(fontsize=8, loc='best')
        axis.grid(alpha=.25)
        axis.set_xticks(np.arange(0., 361., 60.))
        axis.set_xlim(0., 360.)
    for axis in axes[-1, :]:
        axis.axhline(0., color='.55', linewidth=.7)
        axis.set_xlabel('Wind-relative look [deg] · 0 upwind, 180 downwind')
    figure.suptitle(f'C-band VV · {float(reference.wind_speed):g} m/s · {float(reference.incidence):g}°')
    return figure
