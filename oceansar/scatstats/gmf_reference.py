"""Empirical C-band comparisons and opposite-look statistics for numerical GMFs."""

import numpy as np
import xarray as xr

from oceansar.ref_gmfs import cdop as reference_cdop, cmod5n_forward as reference_cmod5n


def cband_reference(gmf, cmod5n_forward=reference_cmod5n, cdop=reference_cdop):
    """Evaluate stereoid's CMOD5.N and CDOP on a wind-from, C-band GMF grid.

    CMOD5.N uses neutral-equivalent U10 and VV. CDOP
    supplies native ASAR Hz, positive for motion toward the radar.
    """
    if gmf.attrs.get('azimuth_reference') != 'wind_from':
        raise ValueError('Evaluate C-band references on a wind-relative grid with 0° upwind')
    if not 4e9 <= gmf.attrs['carrier_frequency_hz'] <= 8e9:
        raise ValueError('CMOD5.N and CDOP are C-band references')
    axes = ('wind_speed', 'incidence', 'azimuth')
    coords = {axis: gmf[axis] for axis in (*axes, 'polarization')}
    wind, incidence, phi = np.meshgrid(*(coords[axis].values for axis in axes), indexing='ij')
    sigma = cmod5n_forward(wind, phi, incidence)
    pols = coords['polarization'].values
    nrcs = np.stack([sigma if pol == 'vv' else np.full_like(sigma, np.nan) for pol in pols], axis=-1)
    doppler = np.stack([cdop(wind, phi, incidence, pol) for pol in pols], axis=-1)
    dims = (*axes, 'polarization')
    return xr.Dataset({
        'nrcs': (dims, nrcs, {'reference_model': 'CMOD5.N', 'units': 'm2/m2'}),
        'doppler_hz': (dims, doppler, {'reference_model': 'CDOP', 'units': 'Hz'}),
    }, coords=coords, attrs={
        'azimuth_reference': 'wind_from',
        'cmod5n_reference': 'https://www.ecmwf.int/en/elibrary/74795-cmod5n-c-band-geophysical-model-function-equivalent-neutral-wind',
        'cdop_reference': 'https://doi.org/10.1109/TGRS.2011.2174998',
    })


def opposite_look_changes(gmf):
    """Resolve paired changes from off into even and odd parts under a 180° look reversal."""
    azimuth = gmf.azimuth.values
    half = azimuth.size//2
    if not half or azimuth.size != 2*half or not np.allclose(azimuth[half:] - azimuth[:half], 180.):
        raise ValueError('Supply a full azimuth grid with opposite-look samples')
    delta_nrcs = 10*np.log10(gmf.nrcs / gmf.nrcs.sel(hmtf_model='off'))
    delta_doppler = gmf.doppler_hz - gmf.doppler_hz.sel(hmtf_model='off')
    change = xr.Dataset({'delta_nrcs_db': delta_nrcs, 'delta_doppler_hz': delta_doppler})
    opposite = change.roll(azimuth=half, roll_coords=False)
    return xr.concat([.5*(change+opposite), .5*(change-opposite)],
                     dim=xr.IndexVariable('component', ['even', 'odd']))
