"""Wind sweeps using the simulator's configured surface and scattering models."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from multiprocessing import get_context

import numpy as np
import xarray as xr
from tqdm.auto import tqdm

from oceansar.ocs_io import ConfigFile
from oceansar.scatstats.radar_stats import RadarSurface


# Reuse one realization's scattering only when the full set of looks fits.
# Larger scenes still run one look at a time through the same evaluator.
_SCATTERING_CACHE_LIMIT = 256 * 2**20


def _wind_gmfs(wind, *, cfg, seeds, naz, cases):
    settings = deepcopy(cfg)
    results = []
    for seed in seeds:
        # Only the modulation changes. Reuse the unmodulated facet powers
        # from this realization's single snapshot across the paired cases.
        scattering = None
        paired = []
        for name, model, rate in cases:
            settings.srg.hmtf_relaxation_rate = rate
            radar = RadarSurface(settings, U10=wind, winddir=None, seed=seed, pol=None,
                                 ntimes=1, hmtf_model=model)
            if len(cases) > 1 and not paired:
                facet_count = radar.surface.Nx*radar.surface.Ny
                values_per_facet = 2*len(radar.pols) + int(radar.specular is not None)
                if naz*facet_count*values_per_facet*8 <= _SCATTERING_CACHE_LIMIT:
                    scattering = {}
            gmf = radar.gmf_dataset([radar.incidence_deg], naz, wind_relative=True,
                                    use_lut=getattr(cfg.srg, 'use_lut', True),
                                    _snapshot_cache=scattering).sel(polarization=list(radar.pols))
            paired.append(gmf.expand_dims(case=[name]))
        results.append(xr.concat(paired, dim='case').expand_dims(seed=[seed]))
    return xr.concat(results, dim='seed').expand_dims(wind_speed=[wind])


def wind_gmfs(config, winds, *, direction_step=15., seeds=(314, 315, 316, 317),
              relaxation_rates=(), workers=1, progress=True):
    """Sweep wind speed and wind-relative look on the configured scene.

    Directions are sampled by rotating the look at fixed wind and swell
    headings in scene coordinates. The reference convention is 0° upwind.
    Supplying rates adds paired orbital-straining cases and a modulation-off
    control. The ``configured`` case always leaves the configured physics in
    effect. Each seed contributes one snapshot.
    """
    cfg = config if isinstance(config, ConfigFile) else ConfigFile(config)
    winds, seeds, rates = tuple(winds), tuple(seeds), tuple(relaxation_rates)
    if not winds or not seeds or not np.all(np.isfinite(winds)) or np.any(np.asarray(winds) <= 0):
        raise ValueError('Supply positive wind speeds and at least one seed')
    if not np.isfinite(direction_step) or not 0 < direction_step <= 360:
        raise ValueError('Direction step must divide 360°')
    naz = int(round(360/direction_step))
    if not np.isclose(naz*direction_step, 360.):
        raise ValueError('Direction step must divide 360°')

    rate = float(getattr(cfg.srg, 'hmtf_relaxation_rate', .0025))
    configured_model = (getattr(cfg.srg, 'hmtf_model', 'legacy') if
                        getattr(cfg.srg, 'use_hmtf', False) and cfg.srg.scat_bragg_enable else 'off')
    cases = [('configured', None, rate)]
    if rates:
        if not cfg.srg.scat_bragg_enable or not np.all(np.isfinite(rates)) or min(rates) < 0:
            raise ValueError('A relaxation sweep requires Bragg scattering and finite nonnegative rates')
        if configured_model != 'off':
            cases.append(('off', 'off', rate))
        cases.extend((f'mu={mu:.12g}', 'orbital_straining', mu) for mu in sorted(set(rates))
                     if configured_model != 'orbital_straining' or mu != rate)

    if int(workers) != workers or workers < 1:
        raise ValueError('workers must be a positive integer')
    workers = int(workers)
    settings = deepcopy(cfg)
    settings.sim.nworkers = max(1, getattr(cfg.sim, 'nworkers', 1)//workers)
    simulate = partial(_wind_gmfs, cfg=settings, seeds=seeds, naz=naz, cases=cases)
    if workers == 1:
        spectra = list(tqdm(map(simulate, winds), total=len(winds), unit='wind', disable=not progress))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as executor:
            spectra = list(tqdm(executor.map(simulate, winds), total=len(winds), unit='wind',
                                disable=not progress))
    result = xr.concat(spectra, dim='wind_speed').assign_coords(
        hmtf_model=('case', [model or configured_model for _, model, _ in cases]),
        relaxation_rate_s_inv=('case', [mu if (model or configured_model) == 'orbital_straining' else np.nan
                                        for _, model, mu in cases]))
    result.attrs.update(directional_swell=int(getattr(cfg.ocean, 'swell_dir_enable', False)),
                        monochromatic_swell=int(cfg.ocean.swell_enable),
                        current_speed_m_s=float(cfg.ocean.current_mag),
                        direction_step_deg=float(direction_step),
                        specular_scattering=int(cfg.srg.scat_spec_enable))
    return result


def cband_errors(gmf, reference):
    """Compare ensemble NRCS, Doppler, and the even upwind–downwind moment."""
    ensemble = gmf.mean('seed')
    nrcs_db = 10*np.log10(ensemble.nrcs/reference.nrcs)
    doppler = ensemble.doppler_hz - reference.doppler_hz
    errors = xr.Dataset({'nrcs_error_db': nrcs_db, 'doppler_error_hz': doppler})
    if np.isin([0., 180.], gmf.azimuth.values).all():
        # The half-sum of the signed opposite-look Dopplers measures the
        # difference in up/down magnitudes. The half-difference is the odd part.
        for name, dataset in [('even_up_down_hz', ensemble), ('reference_even_up_down_hz', reference)]:
            errors[name] = dataset.doppler_hz.sel(azimuth=[0., 180.]).mean('azimuth')
    return errors
