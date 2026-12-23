"""Same-polarization ATI estimates for all non-redundant antenna pairs."""
import numpy as np
import xarray as xr

from oceansar.constants import c


def uwphase(phasor):
    """Unwrap locally around the modal phase; no cross-lag ambiguity resolution."""
    phase = np.angle(phasor)
    finite = phase[np.isfinite(phase)]
    if not finite.size:
        return phase
    nbins = max(1, min(72, int(np.ceil(finite.size / 50))))
    histogram, edges = np.histogram(finite, bins=nbins, range=(-np.pi, np.pi))
    peak = histogram.argmax()
    reference = (edges[peak] + edges[peak+1]) / 2
    return np.angle(phasor * np.exp(-1j * reference)) + reference


def ati_pair_coordinates(coh_lut, baselines, v_orbit, f0, polarizations,
                         azimuth, ground_range, interferogram_count):
    """Validate acquisition metadata and map each pair and polarization to its input plane."""
    baselines = np.asarray(baselines, dtype=float)
    if baselines.ndim != 1 or len(baselines) < 2 or not np.all(np.isfinite(baselines)):
        raise ValueError('ATI requires finite baselines for at least two channels')
    if not np.isfinite(v_orbit) or v_orbit <= 0 or not np.isfinite(f0) or f0 <= 0:
        raise ValueError('ATI requires positive finite v_orbit and f0')
    lut = np.asarray(coh_lut)
    nch, npol = len(baselines), len(polarizations)
    if lut.shape != (nch, npol, nch, npol):
        raise ValueError('InSAR coherence LUT dimensions do not match channels/polarizations')
    pairs = [(i, j) for i in range(nch) for j in range(i+1, nch)]
    indices = np.array([[lut[i, p, j, p] for p in range(npol)] for i, j in pairs], dtype=int)
    for (i, j), selected in zip(pairs, indices):
        if np.any((selected < 0) | (selected >= interferogram_count)):
            raise ValueError(f'InSAR LUT is missing same-polarization pair {i}-{j}')
    times = np.array([(baselines[j]-baselines[i])/(2*v_orbit) for i, j in pairs])
    if np.any(times == 0):
        raise ValueError('ATI pairs require nonzero along-track time separations')
    ds = xr.Dataset(
        coords={
            'pair': [f'{i}-{j}' for i, j in pairs],
            'polarization': polarizations, 'azimuth': azimuth, 'range': ground_range,
            'channel_start': ('pair', [i for i, j in pairs]),
            'channel_end': ('pair', [j for i, j in pairs]),
            'antenna_lag': ('pair', [j-i for i, j in pairs]),
            'baseline_m': ('pair', [baselines[j]-baselines[i] for i, j in pairs]),
            'time_separation_s': ('pair', times),
            'ambiguity_period_hz': ('pair', 1/np.abs(times)),
        },
        attrs={
            'input_f0': float(f0), 'input_v_orbit': float(v_orbit),
            'reference_pair': '0-1', 'ati_time_separation_s': float(times[0]),
            'doppler_velocity_convention': 'v_r = -c * f_D / (2 * f0)',
            'lag_definition': 'channel_end - channel_start',
            'ambiguity_resolution': 'local modal phase only; no cross-lag ambiguity resolution',
        },
    )
    spacing = np.diff(baselines)
    if np.allclose(spacing, spacing[0], rtol=1e-12, atol=0.):
        ds = ds.assign_coords(lag=np.arange(1, nch))
        ds.attrs['lag_averaging'] = 'equal-weight finite pair estimates at the same signed time separation'
    for axis in ('azimuth', 'range'):
        ds[axis].attrs.update(units='m', long_name=f'{axis} window centre')
    ds.time_separation_s.attrs['units'] = 's'
    ds.baseline_m.attrs['units'] = 'm'
    ds.ambiguity_period_hz.attrs['units'] = 'Hz'
    return ds, indices


def ati_pair_maps(coherence, time_separation, f0):
    """Estimate one pair and polarization with its own modal phase reference."""
    values = np.ma.asarray(coherence).filled(np.nan)
    values = np.where(np.isfinite(values) & (np.abs(values) > 0), values, np.nan+0j)
    phase = uwphase(values)
    frequency = phase / (2*np.pi*time_separation)
    velocity = -c*frequency/(2*f0)
    return phase, frequency, velocity, np.abs(values)


def ati_map_attributes(name):
    """Units and statistics shared by the streaming and array estimators."""
    attrs = {}
    if 'radial_velocity' in name:
        attrs['units'] = 'm/s'
    elif name == 'dc' or '_dc' in name or name in ('dc_mean', 'dc_std'):
        attrs['units'] = 'Hz'
    elif 'phase' in name:
        attrs['units'] = 'rad'
    if name.endswith('_std'):
        attrs['statistic'] = (
            'Population spatial standard deviation of finite local map estimates (ddof=0)')
    return attrs


def estimate_ati_pairs(coherences, coh_lut, baselines, v_orbit, f0,
                       polarizations, azimuth, ground_range):
    """Convert all same-polarization antenna pairs to Doppler and velocity.

    Parameters
    ----------
    coherences : complex array
        Complex normalized InSAR coherences, shape (interferogram, azimuth,
        range). Their phases carry the input phase reference.
    coh_lut : integer array
        Lookup table with shape (channel, polarization, channel, polarization),
        mapping each non-redundant pair to its index in coherences.
    baselines : 1D array
        Along-track receive-antenna positions in metres, one per channel.
    v_orbit : float
        Positive orbital speed in m/s.
    f0 : float
        Positive carrier frequency in Hz.
    polarizations : sequence of str
        Polarization labels in lookup-table order.
    azimuth, ground_range : 1D array
        Output pixel-centre coordinates in metres, matching the final two
        dimensions of coherences.

    Returns
    -------
    xarray.Dataset
        pair_dc and pair_radial_velocity maps with axes (pair, polarization,
        azimuth, range), in Hz and m/s. Also includes pair_phase (radians),
        pair_coherence (dimensionless), signed baseline/time separations,
        and finite-map spatial means and population standard deviations.
        Uniformly spaced arrays also include lag averages.
        dc/radial_velocity/phase aliases select pair 0-1.

    Raises
    ------
    ValueError
        Baselines, carrier, speed or lookup table are invalid, or a required
        pair is absent or has zero time separation.

    Notes
    -----
    Each pair uses time separation (baseline_j - baseline_i)/(2*v_orbit).
    Local modal phase unwrapping does not resolve ambiguities across lags.
    Velocity is -c * Doppler / (2*f0). Lag maps are available for uniformly
    spaced arrays, whose pairs at a given index lag share a time separation.
    """
    ds, indices = ati_pair_coordinates(
        coh_lut, baselines, v_orbit, f0, polarizations, azimuth, ground_range, len(coherences))
    dims = ('pair', 'polarization', 'azimuth', 'range')
    names = ('phase', 'dc', 'radial_velocity', 'coherence')
    maps = {}
    shape = indices.shape + (len(azimuth), len(ground_range))
    for (pair, pol), index in np.ndenumerate(indices):
        planes = ati_pair_maps(coherences[index], ds.time_separation_s.values[pair], f0)
        if not maps:
            maps = {name: np.empty(shape, dtype=plane.dtype) for name, plane in zip(names, planes)}
        for name, plane in zip(names, planes):
            maps[name][pair, pol] = plane
    for name, values in maps.items():
        ds[f'pair_{name}'] = (dims, values)
    statistics = ['pair_phase', 'pair_dc', 'pair_radial_velocity']
    if 'lag' in ds.coords:
        lag_maps = []
        for lag in ds.lag.values:
            indices = np.flatnonzero(ds.antenna_lag.values == lag)
            selected = ds.isel(pair=indices)
            lag_maps.append(xr.Dataset({
                'lag_dc': selected.pair_dc.mean('pair', skipna=True),
                'lag_radial_velocity': selected.pair_radial_velocity.mean('pair', skipna=True),
                'lag_valid_pair_count': selected.pair_dc.count('pair'),
                'lag_pair_count': len(indices),
            }).expand_dims(lag=[lag]))
        ds = xr.merge([ds, xr.concat(lag_maps, dim='lag')])
        statistics.extend(('lag_dc', 'lag_radial_velocity'))
    for name in statistics:
        ds[f'{name}_mean'] = ds[name].mean(('azimuth', 'range'), skipna=True)
        ds[f'{name}_std'] = ds[name].std(('azimuth', 'range'), skipna=True)
    for name in ('dc', 'radial_velocity', 'phase'):
        ds[name] = ds[f'pair_{name}'].isel(pair=0, drop=True)
    ds['dc_mean'] = ds.pair_dc_mean.isel(pair=0, drop=True)
    ds['radial_velocity_mean'] = ds.pair_radial_velocity_mean.isel(pair=0, drop=True)
    ds['dc_std'] = ds.pair_dc_std.isel(pair=0, drop=True)
    ds['radial_velocity_std'] = ds.pair_radial_velocity_std.isel(pair=0, drop=True)
    for name in ds.data_vars:
        ds[name].attrs.update(ati_map_attributes(name))
    return ds
