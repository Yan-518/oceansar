"""Estimate along-track interferometric Doppler and radial velocity from InSAR."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import xarray as xr

from oceansar import constants as const
from oceansar import ocs_io
from oceansar import utils
from oceansar.l2_processing_core import multilook_window, multilook_report
from oceansar.memory import memory_limited
from oceansar.ocs_io import product_metadata as metadata
from oceansar.radarsim.ati_pairs import ati_pair_coordinates
from oceansar.radarsim.ati_product import (
    Moments, map_rows, real_values, write_ati_archive, write_ati_product,
)
from oceansar.radarsim.doppler_plots import plot_ati, plot_ati_matrix, symmetric_limit
from oceansar.surfaces import OceanSurface
from oceansar.surfaces.diagnostics import plot_surface_height, surface_plot_grid
from oceansar.surfaces.scene import SurfaceScene
from oceansar.utils.geometry import orbit_to_vel
from oceansar.utils.plotting import finish_plot


def _surface_velocities(surface, scene, incidence, rows):
    fields = surface if scene is None else scene.region(rows, 0., ('Vx', 'Vz'))
    vx, vz = (fields.Vx[rows], fields.Vz[rows]) if scene is None else (fields.Vx, fields.Vz)
    return vx*np.sin(incidence) - vz*np.cos(incidence), vx


def _smoothed_blocks(read, size, counts, window):
    """Apply the original separable smoother with its full azimuth halo."""
    azimuth, ground_range = counts
    left = azimuth // 2
    right = azimuth - 1 - left
    for rows in map_rows(size, step=1024):
        start = max(0, rows.start - left)
        stop = min(size, rows.stop + right)
        raw = read(slice(start, stop))
        values = utils.smooth(raw, ground_range, axis=1, window=window)
        values = utils.smooth(values, azimuth, axis=0, window=window)
        core = slice(rows.start - start, rows.stop - start)
        yield rows, raw[core], values[core]


def _surface_diagnostics(surface, scene, incidence, shape, counts, window,
                         edges, image_extent, cfg):
    moments = Moments()
    histograms = np.zeros((2, edges.size - 1), dtype=np.int64) if edges is not None else None
    preview = None
    if cfg.plot_vel:
        sample_rows, columns, extent = surface_plot_grid(
            surface, scene, shape, image_extent, getattr(cfg, 'plot_surface_domain', 'scene'))
        if sample_rows is not None:
            preview = np.empty((2, sample_rows.size, columns.size), dtype=np.float32), extent

    def read(rows):
        return _surface_velocities(surface, scene, incidence, rows)[0]

    for rows, raw, smoothed in _smoothed_blocks(read, shape[0], counts, window):
        moments.add(smoothed)
        if histograms is not None:
            for index, values in enumerate((raw, smoothed)):
                histograms[index] += np.histogram(values, bins=edges)[0]
        if preview is not None:
            start, stop = sample_rows.searchsorted([rows.start, rows.stop])
            offsets = sample_rows[start:stop] - rows.start
            for index, values in enumerate((raw, smoothed)):
                preview[0][index, start:stop] = values[np.ix_(offsets, columns)]
    return moments.result()[1], histograms, preview


def _input_summaries(source, interior, channels, pols, include_coherence):
    nrcs = np.empty((channels, pols))
    for ch, pol in np.ndindex(nrcs.shape):
        intensity = real_values(source['ml_intensity'], (ch, pol, *interior))
        nrcs[ch, pol] = 10*np.log10(np.mean(intensity))
    if not include_coherence:
        return nrcs, {}
    variables = source['ml_coherence'], source['ml_phase']
    coh_mean = np.empty(variables[0].shape[0], dtype=complex)
    abscoh_mean = np.empty(coh_mean.size)
    for index in range(coh_mean.size):
        magnitude, phase = (real_values(variable, (index, *interior)) for variable in variables)
        coherence = magnitude * np.exp(1j*phase)
        coh_mean[index] = coherence.mean()
        abscoh_mean[index] = np.abs(coherence).mean()
    return nrcs, dict(coh_mean=coh_mean, abscoh_mean=abscoh_mean)


def _estimated_velocity_report(output, ati, pols, incidence, counts, edges):
    """Keep the legacy reference-pair report and process its extra boxcar once."""
    titles = (
        'ESTIMATED RADIAL VELOCITY - INHERITED INSAR MULTILOOKING',
        'ESTIMATED RADIAL VELOCITY - ADDITIONAL BOXCAR SMOOTHING (WIN. SIZE=%dx%d)' % tuple(counts),
        'ESTIMATED HORIZONTAL VELOCITY - INHERITED INSAR MULTILOOKING',
    )
    summaries = np.empty((3, len(pols), 2))
    histograms = []
    for pol, label in enumerate(pols):
        values = ati.radial_velocity.isel(polarization=pol).values
        mean, std = np.mean(values), np.std(values)
        summaries[0, pol] = mean, std
        summaries[2, pol] = np.array([mean, std]) / np.sin(incidence)
        smoothed = Moments()
        for _, _, rows in _smoothed_blocks(values.__getitem__, values.shape[0], counts, 'flat'):
            smoothed.add(rows)
        summaries[1, pol] = smoothed.result()
        if edges is not None:
            histograms.append(np.histogram(values, bins=edges)[0] /
                              max(1, np.count_nonzero(np.isfinite(values))))
    for title, summary in zip(titles, summaries):
        output.write(f'--------------------------------------------\n{title}\n')
        for label, (mean, std) in zip(pols, summary):
            output.write(f'{label} Polarization\nMEAN(EST. V) = {mean:.4f}\nSTD(EST. V) = {std:.4f}\n')
    return summaries[0, :, 0], histograms


def _write_statistics(path, ati, statistics):
    maps = {
        'doppler_hz': 'dc', 'radial_velocity': 'radial_velocity',
        'pair_doppler_hz': 'pair_dc', 'pair_radial_velocity': 'pair_radial_velocity',
    }
    prefixes = ('pair',)
    if 'lag' in ati.dims:
        maps.update(lag_doppler_hz='lag_dc', lag_radial_velocity='lag_radial_velocity')
        prefixes = ('pair', 'lag')
    statistics['doppler_mean_hz'] = ati.dc_mean.values
    statistics['pair_phase_mean_rad'] = ati.pair_phase_mean.values
    statistics['pair_phase_std_rad'] = ati.pair_phase_std.values
    for prefix in prefixes:
        for stat in ('mean', 'std'):
            for quantity, suffix in (('dc', 'doppler_' + stat + '_hz'),
                                     ('radial_velocity', 'radial_velocity_' + stat)):
                statistics[f'{prefix}_{suffix}'] = ati[f'{prefix}_{quantity}_{stat}'].values
    for key, name in (('pairs', 'pair'), ('lags', 'lag'), ('antenna_lag', 'antenna_lag'),
                      ('pair_time_separation_s', 'time_separation_s'),
                      ('lag_pair_count', 'lag_pair_count'), ('azimuth_m', 'azimuth'),
                      ('ground_range_m', 'range')):
        if name in ati:
            statistics[key] = ati[name].values
    write_ati_archive(path, statistics, ati.encoding['source'], maps)


def _plot_velocity_diagnostics(finish, diagnostics, edges, pols):
    if diagnostics['truth_hist'] is not None:
        raw, smoothed = diagnostics['truth_hist'] / diagnostics['truth_size']
        bins = np.diff(edges)
        for values, title, filename in (
                (raw, 'Surface velocity', 'TRUE_radial_vel_hist'),
                (smoothed, 'Surface velocity (low pass filtered)', 'TRUE_radial_vel_ml_hist')):
            figure, axis = plt.subplots()
            axis.stairs(values / bins, edges)
            axis.set(title=title, xlabel='Radial velocity [m/s]', ylabel='PDF', xlim=edges[[0, -1]])
            axis.grid(True)
            finish(figure, filename)
        figure, axis = plt.subplots()
        axis.stairs(raw / bins, edges, label='True')
        for values, label in zip(diagnostics['estimated_hist'], pols):
            axis.stairs(values / bins, edges, label=label)
        axis.set(title='Estimated velocity', xlabel='Radial velocity [m/s]', ylabel='PDF',
                 xlim=edges[[0, -1]])
        axis.grid(True)
        axis.legend()
        finish(figure, 'ATI_radial_vel_hist')

    if diagnostics['preview'] is not None:
        previews, extent = diagnostics['preview']
        for values, title, name in zip(
                previews, ('Surface Radial Velocity', 'Surface Radial Velocity (low pass filtered)'),
                ('TRUE_radial_vel', 'TRUE_radial_vel_ml')):
            figure, axis = plt.subplots()
            limit = symmetric_limit(values)
            image = axis.imshow(values, origin='lower', cmap='bwr', extent=extent,
                                vmin=-limit, vmax=limit)
            axis.set(title=title, xlabel='Ground range [m]', ylabel='Azimuth [m]')
            figure.colorbar(image, ax=axis, label='Radial velocity (m/s)')
            finish(figure, name)


@memory_limited
def ati_process(cfg_file, insar_output_file, ocean_file, output_file, *,
                result_file=None, plot_show=False, plot_bounds=None):
    """Write all-pair ATI maps, spatial statistics and configured diagnostics.

    The output grid retains the full-window region of the InSAR input. Pair
    phase is unwrapped about its mode and converted using the signed time
    separation (receive baseline difference divided by twice orbital speed).
    The input phase reference, including flattening, is retained.

    Returns a disk-backed xarray Dataset, or None for a single-channel input.
    Callers can close the dataset when they have finished reading it.
    """
    cfg = ocs_io.ConfigFile(cfg_file)
    settings = cfg.ati
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plot_path = output_file.parent / settings.plot_path
    if result_file is None:
        result_file = output_file.parent / getattr(getattr(cfg, 'sim', None), 'ati_map_file', 'ati_maps.nc')

    print('Initializing OCEANSAR ATI processor...')
    with Dataset(insar_output_file) as source:
        channels, npol, input_azimuth, input_range = source['ml_intensity'].shape
        pols = metadata.polarizations(source, npol, cfg)
        num_ch = int(source['num_ch'][...])
        inc = np.float64(source['inc_angle'][...])
        v_ground = float(source['v_ground'][...])
        sampling = metadata.azimuth_sampling(source)
        prf = metadata.scalar(source, 'prf', positive=True) if 'prf' in source.variables else sampling
        v_orbit = float(source['v_orbit'][...]) if 'v_orbit' in source.variables else orbit_to_vel(
            float(source['orbit_alt'][...]), ground=False)
        if 'v_orbit' not in source.variables:
            print('InSAR file has no v_orbit metadata; using the circular-orbit approximation')
        spacing = np.array([v_ground / sampling, const.c / (2 * float(source['rg_sampling'][...]) * np.sin(inc))])
        window = getattr(source, 'ml_window', getattr(getattr(cfg, 'insar', None), 'ml_win', settings.ml_win))
        counts, resolution = multilook_window(spacing, window, window_samples=(
            int(source['az_ml'][...]), int(source['rg_ml'][...])))
        report = 'Inherited InSAR ' + multilook_report(counts, spacing, resolution, window)
        target = getattr(source, 'ml_target_resolution_m', None)
        if target is not None:
            report += f'  Target resolution (m): {np.asarray(target).tolist()}\n'
        print(report)
        print(f'Orbital velocity used for ATI timing: {v_orbit:.3f} m/s')

        surface = OceanSurface()
        surface.load(ocean_file, compute=['D', 'V'] if settings.plot_surface else ['V'])
        scene = (None if getattr(surface, 'scene_azimuth_length', None) is None
                 else SurfaceScene.from_saved_surface(surface))
        if scene is None:
            surface.t = 0.
        surface_shape = surface.Vx.shape if scene is None else (scene.Ny, scene.Nx)
        radial, horizontal = Moments(), Moments()
        for rows in map_rows(surface_shape[0], step=1024):
            vr, vx = _surface_velocities(surface, scene, inc, rows)
            radial.add(vr)
            horizontal.add(vx)
        del vr, vx
        radial_mean, radial_std = radial.result()
        az_guard = int(radial_std / v_ground * float(source['sr0'][...]) / spacing[0])
        del radial
        surface_counts, _ = multilook_window(
            (surface.dy, surface.dx), window, resolution=resolution, image_shape=surface_shape)

        left = counts // 2
        right = counts - 1 - left
        left[0], right[0] = max(left[0], az_guard), max(right[0], az_guard)
        stop = np.array([input_azimuth, input_range]) - right
        if np.any(stop <= left):
            raise ValueError('InSAR ROI has no full multilook windows; reduce resolution or enlarge the scene')
        interior = tuple(slice(int(first), int(last)) for first, last in zip(left, stop))
        origin = getattr(source, 'ml_grid_origin_m', None)
        origin_source = 'InSAR ROI origin from focused SLC'
        if origin is None:
            origin = (-(surface.Ly if scene is None else scene.Ly)/2, 0.)
            origin_source = 'legacy assumed scene origin; regenerate InSAR for exact coordinates'
            print(origin_source)
        centre_offset = (counts - 1) / 2 - counts // 2
        azimuth, ground_range = [
            float(start) + (np.arange(rows.start, rows.stop) + offset) * step
            for start, rows, offset, step in zip(origin, interior, centre_offset, spacing)
        ]
        image_extent = [ground_range[0] - spacing[1]/2, ground_range[-1] + spacing[1]/2,
                        azimuth[0] - spacing[0]/2, azimuth[-1] + spacing[0]/2]
        lut = source['coh_lut'][...]
        if num_ch > 1:
            layout, indices = ati_pair_coordinates(
                lut, source['b_ati'][...], v_orbit, float(source['f0'][...]),
                pols, azimuth, ground_range, source['ml_coherence'].shape[0])
            layout = layout.assign_coords(channel=np.arange(channels))
            print('Writing ATI pair and lag maps...' if 'lag' in layout.coords else 'Writing ATI pair maps...')
            layout.attrs.update(
                source_insar=os.path.abspath(insar_output_file),
                acquisition_mode=metadata.acquisition_mode(source, cfg),
                az_sampling=float(sampling), prf=float(prf),
                phase_reference='InSAR phase as stored, including configured flattening',
                coordinate_origin_source=origin_source, window_samples=counts.tolist(),
                pixel_spacing_m=spacing.tolist(), effective_resolution_m=resolution.tolist(),
                window_support_m=(counts*spacing).tolist(),
                valid_roi_samples=[int(left[0]), int(stop[0]), int(left[1]), int(stop[1])])
            write_ati_product(result_file, layout, indices, source, interior)
        nrcs, input_stats = _input_summaries(source, interior, channels, npol, num_ch > 1)

    show = plot_show or not settings.plot_save
    if settings.plot_tex:
        plt.rc('font', family='serif')
        plt.rc('text', usetex=True)

    def finish(figure, name, **kwargs):
        finish_plot(figure, plot_path / f'{name}.{settings.plot_format}',
                    save=settings.plot_save, show=plot_show, **kwargs)

    plot_directory = plot_path if settings.plot_save else None
    if num_ch == 1:
        with output_file.open('w') as output:
            output.write(report + f'\nValid window-centre extent (m): {image_extent}\n')
            _write_nrcs(output, nrcs, pols, spacing)
        if settings.plot_proc_ampl:
            with Dataset(insar_output_file) as source:
                _plot_single_channel_amplitude(source, interior, image_extent, pols, finish)
        if settings.plot_surface:
            _plot_height(surface, scene, image_extent, settings, finish)
        return None

    print('Computing ATI reference statistics in strips...')
    width = max(4*radial_std, .001)
    edges = np.linspace(-abs(radial_mean) - width, abs(radial_mean) + width, 201) if settings.plot_vel_hist else None
    smooth_std, truth_hist, preview = _surface_diagnostics(
        surface, scene, inc, surface_shape, surface_counts, window, edges, image_extent, settings)
    # Once the preview exists, the underlying Fourier fields are no longer needed.
    height = None
    if settings.plot_surface:
        height = plot_surface_height(
            surface, scene, image_extent, getattr(settings, 'plot_surface_domain', 'scene'))
    del surface, scene

    with xr.open_dataset(result_file, engine='h5netcdf', cache=False) as ati:
        with output_file.open('w') as output:
            output.write(report + f'\nValid window-centre extent (m): {image_extent}\n')
            columns = [f'pair_{quantity}_{stat}' for quantity in ('phase', 'dc', 'radial_velocity')
                       for stat in ('mean', 'std')]
            summary = ati[columns].to_dataframe().sort_values('time_separation_s').to_string()
            heading = 'ATI per-pair spatial means and standard deviations (rad, Hz, m/s)'
            output.write(f'{heading}\n{summary}\n\n')
            print(f'{heading}\n{summary}')
            for title, (mean, std) in (
                    ('RADIAL VELOCITY - NO SMOOTHING', (radial_mean, radial_std)),
                    ('RADIAL VELOCITY - SMOOTHING (OCEAN GRID WIN. SIZE=%dx%d)' % tuple(surface_counts),
                     (radial_mean, smooth_std)),
                    ('HORIZONTAL VELOCITY - NO SMOOTHING', horizontal.result())):
                output.write(f'SURFACE {title}\nMEAN(SURF. V) = {mean:.4f}\nSTD(SURF. V) = {std:.4f}\n\n')
            v_r_dop, est_hist = _estimated_velocity_report(output, ati, pols, inc, counts, edges)
            _write_nrcs(output, nrcs, pols, spacing)

        _write_statistics(output_file.parent / 'ati_stats.npz', ati, dict(
            input_stats, nrcs=nrcs, v_r_dop=v_r_dop, v_r_surf=radial_mean,
            v_r_surf_std=radial_std, coh_lut=lut, pols=pols, ml_window=window,
            ml_window_samples=counts, ml_pixel_spacing_m=spacing,
            ml_effective_resolution_m=resolution, ml_window_support_m=counts*spacing))

        print('Generating ATI figures...')
        if height is not None:
            finish(height, 'plot_surface', bbox_inches='tight')
        if any((settings.plot_proc_ampl, settings.plot_coh, settings.plot_coh_all,
                settings.plot_ati_phase, settings.plot_ati_phase_all)):
            plot_ati_matrix(ati, plot_directory, show=show, plot_format=settings.plot_format,
                            bounds=plot_bounds)
        if settings.plot_ati_phase or settings.plot_ati_phase_all or settings.plot_vel or plot_show:
            plot_ati(ati, plot_directory, show=plot_show, plot_format=settings.plot_format,
                     bounds=plot_bounds)
        _plot_velocity_diagnostics(finish, dict(
            truth_hist=truth_hist, truth_size=np.prod(surface_shape),
            estimated_hist=est_hist, preview=preview), edges, pols)

    print('ATI processing finished.')
    return xr.open_dataset(result_file, engine='h5netcdf', cache=False)


def _plot_height(surface, scene, extent, settings, finish):
    figure = plot_surface_height(surface, scene, extent, getattr(settings, 'plot_surface_domain', 'scene'))
    if figure is not None:
        finish(figure, 'plot_surface', bbox_inches='tight')


def _plot_single_channel_amplitude(source, interior, extent, pols, finish):
    rows = tuple(slice(s.start, s.stop, max(1, (s.stop - s.start + 899)//900)) for s in interior)
    for pol, label in enumerate(pols):
        intensity = real_values(source['ml_intensity'], (0, pol, *rows))
        db, amplitude = utils.db(intensity), np.sqrt(intensity)
        for image, name, limits in (
                (db, 'amp_dB', (np.max(db) - 30, None)),
                (amplitude, 'amp', (np.mean(amplitude) - 3*np.std(amplitude),
                                     np.mean(amplitude) + 3*np.std(amplitude)))):
            figure, axis = plt.subplots()
            plotted = axis.imshow(image, extent=extent, origin='lower', cmap='viridis',
                                  vmin=limits[0], vmax=limits[1], interpolation='nearest')
            axis.set(title='Amplitude', xlabel='Ground range [m]', ylabel='Azimuth [m]')
            figure.colorbar(plotted, ax=axis)
            finish(figure, f'{name}_{label}')


def _write_nrcs(output, nrcs, pols, spacing):
    for pol, label in enumerate(pols):
        output.write(f'{label} Polarization\nEstimated mean NRCS = {nrcs[0, pol]:5.2f}\n')
    output.write(f'GROUND RANGE GRID SPACING = {spacing[1]:.4f}\nAZIMUTH GRID SPACING = {spacing[0]:.4f}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--cfg_file')
    parser.add_argument('-p', '--proc_file')
    parser.add_argument('-s', '--ocean_file')
    parser.add_argument('-o', '--output_file')
    args = parser.parse_args()
    ati_process(args.cfg_file, args.proc_file, args.ocean_file, args.output_file)
